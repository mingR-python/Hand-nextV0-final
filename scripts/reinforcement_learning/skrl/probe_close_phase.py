"""精确探测：在「下降/闭合」阶段施加偏移，能否减少推挤。

昨天（2026-12-23）在「接近阶段」施加偏移失败，因为诊断显示
推挤实际发生在下降(phase1)与闭合(phase2)，不在接近(phase0)。

本脚本按正确时机重做，并且：
  · 每个配置 40 回合（二项标准差降到 ~5pp）
  · 同时报告成功率与推开距离
  · 覆盖 Z 轴（下探高度）与 XY 平面
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

# 阶段边界（与 PHASE_STEPS=(42,30,19,24,10) 一致）
PHASE_END = (42, 72, 91, 115, 125)


def phase_of(step_idx: int) -> int:
    for phase, end in enumerate(PHASE_END):
        if step_idx < end:
            return phase
    return 4


# 干预的目标阶段：下降 + 闭合
TARGET_PHASES = (1, 2)

# 探测的偏移：XY 四方 + Z 三档（Z 最关键——下探太深会压到物体）
OFFSETS = [
    ("Z_up_0.5",      (0.0, 0.0, 0.5)),
    ("Z_up_1.0",      (0.0, 0.0, 1.0)),
    ("Z_down_0.5",    (0.0, 0.0, -0.5)),
    ("X_plus_0.5",    (0.5, 0.0, 0.0)),
    ("X_plus_1.0",    (1.0, 0.0, 0.0)),
    ("X_minus_0.5",   (-0.5, 0.0, 0.0)),
    ("Y_plus_0.5",    (0.0, 0.5, 0.0)),
    ("Y_minus_0.5",   (0.0, -0.5, 0.0)),
    ("Z_up_X_plus",   (0.5, 0.0, 0.5)),
]


def run_config(env, offset, episodes: int, base_seed: int) -> dict:
    """在下降/闭合阶段施加固定偏移。"""
    results = []
    for index in range(episodes):
        env._forced_seed = base_seed + index
        env.reset()
        done, info = False, {}
        while not done:
            action = np.zeros(22, dtype=np.float32)
            if offset is not None and phase_of(env.step_idx) in TARGET_PHASES:
                action[0] = offset[0]
                action[1] = offset[1]
                action[2] = offset[2]
            _o, _r, term, trunc, info = env.step(action)
            done = bool(term) or bool(trunc)
        results.append({
            "success": bool(info.get("success")),
            "max_push": float(info.get("max_push_m", 0.0)),
        })
    n = len(results)
    ok = sum(r["success"] for r in results)
    return {"success": ok, "n": n, "rate": ok / n,
            "mean_push": float(np.mean([r["max_push"] for r in results])),
            "median_push": float(np.median([r["max_push"] for r in results]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--base-seed", type=int, default=20000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    report = {}
    try:
        base = run_config(env, None, args.episodes, args.base_seed)
        report["baseline"] = base
        print(f"\n{'='*82}")
        print(f"下降/闭合阶段偏移探测（{args.episodes} 回合/组，种子 {args.base_seed}+）")
        print(f"{'='*82}")
        print(f"{'偏移':<16} {'成功率':>10} {'Δrate':>8} {'平均推开':>11} {'中位推开':>11}")
        print(f"{'-'*82}")
        print(f"{'baseline':<16} {base['rate']:>9.0%} {'-':>8} "
              f"{base['mean_push']*1000:>9.1f}mm {base['median_push']*1000:>9.1f}mm", flush=True)

        for name, offset in OFFSETS:
            out = run_config(env, offset, args.episodes, args.base_seed)
            report[name] = out
            delta = out["rate"] - base["rate"]
            marker = "  ← 更好" if delta > 0.07 else ("  ← 推开更少" if out["mean_push"] < base["mean_push"] * 0.75 else "")
            print(f"{name:<16} {out['rate']:>9.0%} {delta:>+8.0%} "
                  f"{out['mean_push']*1000:>9.1f}mm {out['median_push']*1000:>9.1f}mm{marker}", flush=True)
    finally:
        env.close()

    print(f"{'='*82}\n")

    others = {k: v for k, v in report.items() if k != "baseline"}
    best_rate = max(others.items(), key=lambda kv: kv[1]["rate"])
    best_push = min(others.items(), key=lambda kv: kv[1]["mean_push"])
    print("结论：")
    if best_rate[1]["rate"] > base["rate"] + 0.07:
        print(f"  ✓ 存在显著更优的偏移：{best_rate[0]} → {best_rate[1]['rate']:.0%} "
              f"vs 基线 {base['rate']:.0%}")
        print("    → PPO 有明确学习方向，值得大规模训练")
    else:
        print(f"  ✗ 没有偏移显著超过基线（最佳 {best_rate[0]} {best_rate[1]['rate']:.0%} "
              f"vs {base['rate']:.0%}）")
    if best_push[1]["mean_push"] < base["mean_push"] * 0.75:
        print(f"  ✓ 存在显著降低推挤的偏移：{best_push[0]} → "
              f"{best_push[1]['mean_push']*1000:.0f}mm vs {base['mean_push']*1000:.0f}mm")
    print()

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
