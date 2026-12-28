"""端到端验证：把 BASE_CLEARANCE 从 0.19 提到 0.30，完整分拣是否更快/更稳？

═══════════════════════════════════════════════════════════════
前置结论（已实测）
═══════════════════════════════════════════════════════════════

  · 单次抓取（无重试）：物体距基座 <0.34m 时成功率 9–12%，>=0.34m 时 87–100%
    （`diagnose_collision.py`，相关系数 +0.705）
  · 采样下限提到 0.30 时，9 件物体仍能全部生成，且最近物体 0.347m
    （`probe_clearance_feasible.py`）

═══════════════════════════════════════════════════════════════
本脚本的回答
═══════════════════════════════════════════════════════════════

**量产管线有 9 偏航 × 8 重试，会不会把这些失败都救回来？**

如果会 —— 那改 clearic 就没意义（只影响单次诊断指标）。
如果不会 —— 那提高 clearance 能减少重试次数，节省时间、降低失败风险。

测量指标：
  · 完整分拣成功与否（9/9）
  · 总尝试次数（重试越少越好）
  · 总步数（时间代理）
  · 近基座物体数量
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# 允许直接运行
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dexsuite.environments.single.sorting.layout as layout_mod
from scripts import train_sorting_act as act
from scripts.sorting_pick_place import CHECKPOINT, Sorter, load_predictions


def run_sorting(clearance: float, seed: int, device: str = "cpu") -> dict:
    """在指定 clearance 下跑一次完整 9 件分拣。"""
    original = layout_mod.BASE_CLEARANCE
    layout_mod.BASE_CLEARANCE = clearance
    env = None
    try:
        env = act.make_env(device=device, task="sorting_shape_color")
        predictions = load_predictions(CHECKPOINT, env.device)
        sorter = Sorter(env, predictions, seed)
        result = sorter.run()
        positions = [e.get_pos().cpu().numpy() for e in env.objects]
        dists = [float(np.linalg.norm(p[:2])) for p in positions]
        attempts = result.get("attempts", [])
        return {
            "ok": True,
            "success": bool(result.get("success")),
            "placements": sum(1 for row in result.get("final", [])
                              if row.get("placed") if isinstance(row, dict)),
            "n_attempts": len(attempts) if isinstance(attempts, list) else 0,
            "steps": int(result.get("steps", 0)),
            "n_near_base": sum(1 for d in dists if d < 0.34),
            "min_dist": min(dists) if dists else 0.0,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        layout_mod.BASE_CLEARANCE = original


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[211, 212, 213])
    parser.add_argument("--clearances", type=float, nargs="+", default=[0.19, 0.30])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    print(f"\n{'='*84}")
    print("端到端验证：完整 9 件分拣（有重试）")
    print(f"{'='*84}")
    print(f"{'clearance':<11} {'seed':<6} {'成功':>5} {'放置':>5} {'尝试次数':>9} "
          f"{'总步数':>8} {'近基座件':>9}")
    print(f"{'-'*84}")

    report = {}
    for clearance in args.clearances:
        rows = []
        for seed in args.seeds:
            r = run_sorting(clearance, seed, args.device)
            rows.append({"seed": seed, **r})
            if r.get("ok"):
                print(f"{clearance:<11.2f} {seed:<6} "
                      f"{'是' if r['success'] else '否':>5} "
                      f"{r['placements']:>4}/9 {r['n_attempts']:>9} "
                      f"{r['steps']:>8} {r['n_near_base']:>9}", flush=True)
            else:
                print(f"{clearance:<11.2f} {seed:<6} 失败: {r.get('error', '?')[:40]}", flush=True)
        report[str(clearance)] = rows

    print(f"\n{'='*84}")
    print("汇总")
    print(f"{'='*84}")
    print(f"{'clearance':<12} {'成功率':>10} {'平均尝试':>10} {'平均步数':>10} {'平均近基座':>11}")
    print(f"{'-'*84}")
    for clearance, rows in report.items():
        ok = [r for r in rows if r.get("ok")]
        if not ok:
            print(f"{clearance:<12} 全部失败")
            continue
        n = len(ok)
        succ = sum(1 for r in ok if r["success"])
        att = np.mean([r["n_attempts"] for r in ok])
        steps = np.mean([r["steps"] for r in ok])
        near = np.mean([r["n_near_base"] for r in ok])
        print(f"{clearance:<12} {succ:>4}/{n:<3}{succ/n:>5.0%} {att:>10.1f} "
              f"{steps:>10.0f} {near:>11.1f}")

    # 对比判定
    keys = list(report)
    if len(keys) >= 2 and "0.19" in report:
        base = [r for r in report["0.19"] if r.get("ok")]
        alt_key = [k for k in keys if k != "0.19"][0]
        alt = [r for r in report[alt_key] if r.get("ok")]
        if base and alt:
            print(f"\n{'='*84}")
            print(f"对比：0.19（当前） vs {alt_key}")
            print(f"{'-'*84}")
            d_att = np.mean([r["n_attempts"] for r in alt]) - np.mean([r["n_attempts"] for r in base])
            d_steps = np.mean([r["steps"] for r in alt]) - np.mean([r["steps"] for r in base])
            print(f"  尝试次数变化  {d_att:+.1f} 次")
            print(f"  总步数变化    {d_steps:+.0f} 步")
            print(f"  近基座件数    {np.mean([r['n_near_base'] for r in base]):.1f} → "
                  f"{np.mean([r['n_near_base'] for r in alt]):.1f}")
            if d_att < -0.5 or d_steps < -50:
                print(f"  ✓ 有实质改善（重试更少 / 更快）")
            elif abs(d_att) <= 0.5 and abs(d_steps) <= 50:
                print(f"  ~ 改善不明显 —— 重试机制已经把近基座问题抵消了")
            else:
                print(f"  ✗ 反而变差")

    print(f"{'='*84}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
