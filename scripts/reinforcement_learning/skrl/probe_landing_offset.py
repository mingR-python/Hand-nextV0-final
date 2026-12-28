"""落点偏移探测：在整条轨迹的抓取原点上加偏移，而不是在残差动作上。

═══════════════════════════════════════════════════════════════
为什么这个和之前的固定偏移不一样
═══════════════════════════════════════════════════════════════

之前 `probe_close_phase.py` 的偏移是加在**残差动作空间**里：

    action[0] = offset[0]      # ±2cm 残差，逐帧微调已生成的轨迹

而这里改的是 `env.origin`——BC-T 整条 125 步轨迹的**落点基准**：

    env.origin = visual_origin(...) + offset     # 轨迹整体平移

两者不是一回事：
  · 残差偏移：受 ±2cm 物理上限约束，且只影响当前帧
  · 落点偏移：整条轨迹一起移，不受残差上限约束

`perturb_scan` 里有个暗示：物体偏移 5mm 时成功率 83%（比 baseline 78% 还高），
15mm 时 82%，而 10mm/20mm 是 78%。这种非单调性提示落点可能有系统性偏差。

═══════════════════════════════════════════════════════════════
统计口径
═══════════════════════════════════════════════════════════════

每组默认 1000 回合。基线约 77%，二项标准差约 1.3pp，
检测 +5pp 提升（alpha=0.05, power=0.8）需要约 1021 回合/组。

小样本（25-100 回合）只能否证大幅改善，不能否证小幅改善——
这是之前几轮探测的方法学局限，这次不再重复。

用法：
    python -m scripts.reinforcement_learning.skrl.probe_landing_offset \
        --episodes 1000 --workers 12 --output outputs/rl/landing_offset.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

# 要扫的偏移：(dx, dy, dz)，单位米
# XY 扫四方向，Z 单独扫——因为 perturb_scan 显示抬高 Z 反而变差，
# 这里用更细的粒度确认下探深度是否有最优值。
OFFSETS = {
    "baseline":      (0.000, 0.000, 0.000),
    "x+3":           (0.003, 0.000, 0.000),
    "x+5":           (0.005, 0.000, 0.000),
    "x+8":           (0.008, 0.000, 0.000),
    "x+12":          (0.012, 0.000, 0.000),
    "x-3":           (-0.003, 0.000, 0.000),
    "x-5":           (-0.005, 0.000, 0.000),
    "x-8":           (-0.008, 0.000, 0.000),
    "x-12":          (-0.012, 0.000, 0.000),
    "y+5":           (0.000, 0.005, 0.000),
    "y-5":           (0.000, -0.005, 0.000),
    "y+10":          (0.000, 0.010, 0.000),
    "y-10":          (0.000, -0.010, 0.000),
    "z+2":           (0.000, 0.000, 0.002),
    "z+4":           (0.000, 0.000, 0.004),
    "z-2":           (0.000, 0.000, -0.002),
}


def _worker(task: tuple) -> dict:
    """跑一组偏移的若干回合。"""
    name, dx, dy, dz, episodes, base_seed = task

    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")

    import torch
    torch.set_num_threads(1)

    from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           use_robust_ik=True, frame_stack=4)
    rows = []
    try:
        for i in range(episodes):
            seed = base_seed + i
            env._forced_seed = seed
            env.reset()
            # reset 之后 origin 已算好，直接平移
            if dx or dy or dz:
                env.origin = env.origin + torch.tensor(
                    (dx, dy, dz), dtype=env.origin.dtype, device=env.origin.device
                )
            done, info, steps = False, {}, 0
            while not done:
                _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
                done = bool(term) or bool(trunc)
                steps += 1
            rows.append({
                "seed": seed,
                "success": bool(info.get("success")),
                "lift": float(info.get("lift_m", 0.0)),
                "contacts": int(info.get("contacts", 0)),
                "class_id": int(info.get("class_id", -1)),
                "steps": steps,
            })
    finally:
        env.close()

    n = len(rows)
    ok = sum(r["success"] for r in rows)
    return {
        "name": name, "offset_mm": [dx * 1000, dy * 1000, dz * 1000],
        "n": n, "success": ok, "rate": ok / n if n else 0.0,
        "rows": rows,
    }


def _run_group(args) -> dict:
    return _worker(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=1000,
                        help="每组回合数（默认 1000，检测 +5pp 所需）")
    parser.add_argument("--workers", type=int, default=12, help="并行进程数")
    parser.add_argument("--base-seed", type=int, default=40000,
                        help="起始种子（避开之前用过的池）")
    parser.add_argument("--output", type=Path, default=Path("outputs/rl/landing_offset.json"))
    parser.add_argument("--only", type=str, default=None,
                        help="只跑指定配置，逗号分隔，如 baseline,x+5")
    args = parser.parse_args()

    names = list(OFFSETS) if not args.only else [s.strip() for s in args.only.split(",")]
    tasks = [(n, *OFFSETS[n], args.episodes, args.base_seed) for n in names]

    print(f"\n{'='*78}")
    print(f"落点偏移探测：{len(tasks)} 组 × {args.episodes} 回合 = {len(tasks)*args.episodes} 回合")
    print(f"并行 {args.workers} 进程，种子 {args.base_seed}+")
    print(f"{'='*78}\n", flush=True)

    t0 = time.time()
    ctx = mp.get_context("spawn")
    results = {}
    # 按回合数从大到小排，先启动长任务，缩短总墙钟
    tasks_sorted = sorted(tasks, key=lambda t: -t[4])
    with ctx.Pool(processes=args.workers) as pool:
        for res in pool.imap_unordered(_run_group, tasks_sorted):
            results[res["name"]] = res
            print(f"  {res['name']:<12} {res['success']:>4}/{res['n']:<4} "
                  f"({res['rate']*100:5.1f}%)   {time.time()-t0:.0f}s", flush=True)

    # 汇总
    base = results.get("baseline")
    base_rate = base["rate"] if base else None
    print(f"\n{'-'*78}")
    print(f"{'配置':<12} {'偏移(mm)':>18} {'成功率':>8} {'Δ':>8} {'95%CI':>14}")
    print(f"{'-'*78}")
    for name in names:
        if name not in results:
            continue
        r = results[name]
        n = r["n"]
        rate = r["rate"]
        se = (rate * (1 - rate) / n) ** 0.5 if n else 0
        ci = f"±{1.96*se*100:.1f}pp"
        delta = f"{(rate-base_rate)*100:+.1f}pp" if base_rate is not None and name != "baseline" else "—"
        off = "(" + ", ".join(f"{v:+.0f}" for v in r["offset_mm"]) + ")"
        print(f"{name:<12} {off:>18} {rate*100:7.1f}% {delta:>8} {ci:>14}")
    print(f"{'-'*78}")

    if base_rate is not None:
        sig = []
        for name, r in results.items():
            if name == "baseline":
                continue
            n1, n2 = r["n"], base["n"]
            p1, p2 = r["rate"], base_rate
            pbar = (p1 * n1 + p2 * n2) / (n1 + n2)
            se = (pbar * (1 - pbar) * (1 / n1 + 1 / n2)) ** 0.5
            if se > 0:
                z = (p1 - p2) / se
                if abs(z) > 1.96:
                    sig.append((name, (p1 - p2) * 100, z))
        print()
        if sig:
            print("统计显著（|z|>1.96）的偏移：")
            for name, d, z in sorted(sig, key=lambda x: -abs(x[1])):
                print(f"  {name:<12} {d:+.1f}pp   z={z:+.2f}")
        else:
            print("没有任何偏移达到统计显著（|z|>1.96）。")
            print("→ 说明落点偏移这个维度没有可利用的系统性偏差。")

    print(f"\n墙钟 {time.time()-t0:.0f}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                    for k, v in results.items()},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    args.output.with_suffix(".rows.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
