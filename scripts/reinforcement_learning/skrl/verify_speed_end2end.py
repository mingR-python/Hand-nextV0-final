"""端到端验证：压缩执行步数，完整 9 件分拣是否更快且成功率不降？

═══════════════════════════════════════════════════════════════
为什么不能直接改 PHASE_STEPS
═══════════════════════════════════════════════════════════════

`train_sorting_bc_t.py:165`：

    features = torch.stack([act.feature(class_id, *row) for row in act.SCHEDULE])

BC-T 权重的输入序列长度必须与训练时一致（125 步）。
把 PHASE_STEPS 改小 → SCHEDULE 变短 → **BC-T 权重直接不能用**。

═══════════════════════════════════════════════════════════════
正确做法：运行时抽取执行子集
═══════════════════════════════════════════════════════════════

BC-T 仍按 125 步推理（权重不动），但在 `Sorter.grasp_commands` 生成的
指令列表里按比例抽取子集执行：

  · 接近/下降/闭合/抬升：按 keep_ratio 抽稀（保首尾）
  · 保持阶段：可以抽得更狠（腕部静止，只等物理稳定）

本脚本对比不同 keep_ratio 下的：
  · 9 件是否全部完成（成功率）
  · 总执行步数（时间）
  · 总耗时（墙钟）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_sorting_act as act
from scripts.sorting_pick_place import CHECKPOINT, Sorter, load_predictions


def thin_commands(commands, keep_ratio: float, hold_ratio: float | None = None):
    """按阶段抽取指令子集，保留每段的第一个和最后一个。"""
    if hold_ratio is None:
        hold_ratio = keep_ratio

    out = []
    index = 0
    while index < len(commands):
        stage = commands[index].stage
        block = []
        while index < len(commands) and commands[index].stage == stage:
            block.append(commands[index])
            index += 1

        ratio = hold_ratio if stage == "放置静置" else keep_ratio
        if ratio >= 1.0 or len(block) <= 2:
            out.extend(block)
            continue

        n_keep = max(2, int(round(len(block) * ratio)))
        # 均匀抽取，含首尾
        picks = np.linspace(0, len(block) - 1, n_keep).round().astype(int)
        out.extend(block[i] for i in np.unique(picks))
    return out


def run_sorting(seed: int, keep_ratio: float, hold_ratio: float | None,
                device: str = "cpu") -> dict:
    """跑一次完整分拣，返回成功率与步数。"""
    env = None
    try:
        env = act.make_env(device=device, task="sorting_shape_color")
        predictions = load_predictions(CHECKPOINT, env.device)
        sorter = Sorter(env, predictions, seed)

        if keep_ratio < 1.0:
            original = sorter.grasp_commands

            def thinned(detection, yaw_deg):
                commands, offset = original(detection, yaw_deg)
                return thin_commands(commands, keep_ratio, hold_ratio), offset

            sorter.grasp_commands = thinned

        start = time.time()
        result = sorter.run()
        elapsed = time.time() - start

        placements = sum(1 for row in result.get("final", [])
                         if isinstance(row, dict) and row.get("placed"))
        return {
            "ok": True,
            "success": bool(result.get("success")),
            "placements": placements,
            "steps": int(result.get("steps", 0)),
            "attempts": len(result.get("attempts", [])),
            "elapsed_s": elapsed,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[211, 212])
    parser.add_argument("--ratios", type=float, nargs="+", default=[1.0, 0.9, 0.8])
    parser.add_argument("--hold-ratio", type=float, default=None,
                        help="保持阶段单独的比例，缺省与 keep_ratio 相同")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    print(f"\n{'='*86}")
    print("端到端速度验证：抽取执行步数（BC-T 权重不动）")
    print(f"{'='*86}")
    print(f"{'保留比例':<10} {'seed':<6} {'成功':>5} {'放置':>6} {'步数':>7} "
          f"{'尝试':>5} {'墙钟(s)':>9}")
    print(f"{'-'*86}")

    report = {}
    for ratio in args.ratios:
        rows = []
        for seed in args.seeds:
            r = run_sorting(seed, ratio, args.hold_ratio, args.device)
            rows.append({"seed": seed, **r})
            if r.get("ok"):
                print(f"{ratio:<10.2f} {seed:<6} "
                      f"{'是' if r['success'] else '否':>5} "
                      f"{r['placements']:>5}/9 {r['steps']:>7} "
                      f"{r['attempts']:>5} {r['elapsed_s']:>9.1f}", flush=True)
            else:
                print(f"{ratio:<10.2f} {seed:<6} 失败: {r.get('error', '?')[:44]}", flush=True)
        report[str(ratio)] = rows

    print(f"\n{'='*86}")
    print("汇总")
    print(f"{'='*86}")
    print(f"{'保留比例':<12} {'成功率':>10} {'平均步数':>10} {'平均尝试':>10} {'平均墙钟':>10}")
    print(f"{'-'*86}")
    base_steps = None
    for ratio, rows in report.items():
        ok = [r for r in rows if r.get("ok")]
        if not ok:
            print(f"{ratio:<12} 全部失败")
            continue
        n = len(ok)
        succ = sum(1 for r in ok if r["success"])
        steps = np.mean([r["steps"] for r in ok])
        att = np.mean([r["attempts"] for r in ok])
        el = np.mean([r["elapsed_s"] for r in ok])
        if base_steps is None:
            base_steps = steps
        gain = (base_steps - steps) / base_steps * 100 if base_steps else 0.0
        print(f"{ratio:<12} {succ:>4}/{n:<3}{succ/n:>5.0%} {steps:>10.0f} "
              f"{att:>10.1f} {el:>10.1f}   ({gain:+.1f}% 步数)")

    print(f"{'='*86}\n")
    print("判定标准：所有种子 9/9 通过，且平均步数显著下降 → 可用于生产")
    print(f"{'='*86}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
