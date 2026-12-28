"""受控实验：接近阶段的固定偏移能否减少「推开物体」。

不依赖 PPO。用一个固定的、方向已知的偏移去扰动接近轨迹，
测量推开距离与成功率如何变化。

目的是回答：残差在接近阶段是否有「可优化的方向」。
如果任何方向的偏移都不能降低推开距离，PPO 也学不到东西。
如果某个方向明显更好，PPO 就有明确的学习目标。
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

# 探测方向：XY 平面 8 个方位 × 2 个幅度
DIRECTIONS = [
    (1, 0), (-1, 0), (0, 1), (0, -1),
    (0.707, 0.707), (-0.707, 0.707), (0.707, -0.707), (-0.707, -0.707),
]
MAGNITUDES = (0.5, 1.0)


def run_config(env, offset_xy, episodes, base_seed) -> dict:
    """在接近阶段施加固定 XY 偏移，返回统计。"""
    results = []
    for index in range(episodes):
        env._forced_seed = base_seed + index
        env.reset()
        done, info = False, {}
        while not done:
            action = np.zeros(22, dtype=np.float32)
            phase = (0 if env.step_idx < 42 else 1 if env.step_idx < 72
                     else 2 if env.step_idx < 91 else 3 if env.step_idx < 115 else 4)
            if phase <= 1 and offset_xy is not None:
                action[0] = offset_xy[0]  # 残差 x
                action[1] = offset_xy[1]  # 残差 y
            _o, _r, term, trunc, info = env.step(action)
            done = bool(term) or bool(trunc)
        results.append({
            "success": bool(info.get("success")),
            "max_push": float(info.get("max_push_m", 0.0)),
        })
    n = len(results)
    ok = sum(r["success"] for r in results)
    return {
        "success": ok, "n": n, "rate": ok / n,
        "mean_push": float(np.mean([r["max_push"] for r in results])),
        "median_push": float(np.median([r["max_push"] for r in results])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--base-seed", type=int, default=21000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    report = {}
    try:
        base = run_config(env, None, args.episodes, args.base_seed)
        report["baseline"] = base
        print(f"\n{'='*76}")
        print(f"接近阶段固定偏移探测（{args.episodes} 回合 / 组，零残差为基准）")
        print(f"{'='*76}")
        print(f"{'偏移方向':<14} {'幅度':>6} {'成功率':>10} {'平均推开':>11} {'中位推开':>11}")
        print(f"{'-'*76}")
        print(f"{'baseline':<14} {'-':>6} {base['rate']:>9.0%} "
              f"{base['mean_push']*1000:>9.1f}mm {base['median_push']*1000:>9.1f}mm", flush=True)

        for (dx, dy), mag in itertools.product(DIRECTIONS, MAGNITUDES):
            out = run_config(env, (dx * mag, dy * mag), args.episodes, args.base_seed)
            label = f"({dx:+.2f},{dy:+.2f})"
            key = f"{label}_m{mag:g}"
            report[key] = out
            delta = out["rate"] - base["rate"]
            push_delta = out["mean_push"] - base["mean_push"]
            marker = ""
            if out["rate"] > base["rate"] + 0.04:
                marker = "  ← 更好"
            elif out["mean_push"] < base["mean_push"] * 0.7:
                marker = "  ← 推开更少"
            print(f"{label:<14} {mag:>6g} {out['rate']:>9.0%} "
                  f"{out['mean_push']*1000:>9.1f}mm {out['median_push']*1000:>9.1f}mm"
                  f"  (Δrate {delta:+.0%}, Δpush {push_delta*1000:+.0f}mm){marker}", flush=True)
    finally:
        env.close()

    print(f"{'='*76}\n")

    # 结论性判断
    best_rate = max((v for k, v in report.items() if k != "baseline"),
                    key=lambda r: r["rate"])
    best_push = min((v for k, v in report.items() if k != "baseline"),
                    key=lambda r: r["mean_push"])
    print("结论：")
    if best_rate["rate"] > base["rate"] + 0.04:
        print(f"  ✓ 存在能提升成功率的固定偏移：{best_rate['rate']:.0%} vs {base['rate']:.0%}")
        print("    → PPO 有明确的学习方向，值得训练")
    else:
        print(f"  ✗ 没有任何固定偏移能提升成功率（最佳 {best_rate['rate']:.0%} vs {base['rate']:.0%}）")
    if best_push["mean_push"] < base["mean_push"] * 0.7:
        print(f"  ✓ 存在能显著降低推开的偏移：{best_push['mean_push']*1000:.0f}mm "
              f"vs {base['mean_push']*1000:.0f}mm")
    else:
        print(f"  ✗ 不能降低推开距离（最佳 {best_push['mean_push']*1000:.0f}mm "
              f"vs {base['mean_push']*1000:.0f}mm）")
    print()

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
