"""查找「BC-T 会崩、但残差够得着」的扰动强度。

这是让 PPO 有发挥空间的前提条件：
  · 扰动太小  → BC-T 不受影响，残差没活干（= 已测的标称环境，打平）
  · 扰动太大  → BC-T 崩了，残差也救不了（偏差超出 ±2cm 权限）
  · 中间区间  → BC-T 崩，残差能修 ← 目标

对每种扰动扫一遍强度，报告 BC-T（零残差）的成功率曲线。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.reinforcement_learning.skrl.perturb import PerturbConfig, Perturbation
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def run_config(cfg: PerturbConfig, episodes: int, base_seed: int) -> dict:
    """在给定扰动下跑零残差（纯 BC-T），测成功率。"""
    perturb = Perturbation(cfg) if cfg.enabled else None
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True,
                           residual_scale=1.0, perturb=perturb)
    rows = []
    try:
        for index in range(episodes):
            env.episode_count = index % 3
            env._forced_seed = base_seed + index
            env.reset()
            done, info = False, {}
            while not done:
                _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
                done = bool(term) or bool(trunc)
            rows.append({
                "success": bool(info.get("success")),
                "push": float(info.get("max_push_m", 0.0)),
                "class_id": int(info.get("class_id", -1)),
            })
    finally:
        env.close()
    n = len(rows)
    ok = sum(r["success"] for r in rows)
    return {"n": n, "success": ok, "rate": ok / n,
            "mean_push": float(np.mean([r["push"] for r in rows]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--base-seed", type=int, default=80000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = {}

    print(f"\n{'='*80}")
    print(f"扰动强度扫描（BC-T 零残差，{args.episodes} 回合/组，种子 {args.base_seed}+）")
    print(f"{'='*80}")
    print(f"{'扰动':<34} {'成功率':>10} {'Δ vs 基准':>12} {'平均推开':>11}")
    print(f"{'-'*80}")

    base = run_config(PerturbConfig(), args.episodes, args.base_seed)
    report["baseline"] = base
    print(f"{'无扰动（基准）':<34} {base['rate']:>9.0%} {'—':>12} "
          f"{base['mean_push']*1000:>9.1f}mm", flush=True)

    # 1. 物体在执行中被移动 —— 最贴合已诊断的失败机制
    print(f"\n{'-'*80}\n物体位移（在执行中一次性推走，模拟世界变化）\n{'-'*80}")
    for mm in (5, 10, 15, 20, 30, 50):
        cfg = PerturbConfig(object_shift_m=mm / 1000.0, object_shift_step=45)
        out = run_config(cfg, args.episodes, args.base_seed)
        report[f"object_shift_{mm}mm"] = out
        d = out["rate"] - base["rate"]
        print(f"{cfg.describe():<34} {out['rate']:>9.0%} {d:>+12.0%} "
              f"{out['mean_push']*1000:>9.1f}mm", flush=True)

    # 2. 动作噪声
    print(f"\n{'-'*80}\n动作噪声（每步关节目标加高斯噪声）\n{'-'*80}")
    for sigma in (0.002, 0.005, 0.01, 0.02):
        cfg = PerturbConfig(action_noise=sigma)
        out = run_config(cfg, args.episodes, args.base_seed)
        report[f"noise_{sigma}"] = out
        d = out["rate"] - base["rate"]
        print(f"{cfg.describe():<34} {out['rate']:>9.0%} {d:>+12.0%} "
              f"{out['mean_push']*1000:>9.1f}mm", flush=True)

    # 3. 动作延迟
    print(f"\n{'-'*80}\n动作延迟（模拟控制延迟）\n{'-'*80}")
    for delay in (1, 2, 3):
        cfg = PerturbConfig(action_delay=delay)
        out = run_config(cfg, args.episodes, args.base_seed)
        report[f"delay_{delay}"] = out
        d = out["rate"] - base["rate"]
        print(f"{cfg.describe():<34} {out['rate']:>9.0%} {d:>+12.0%} "
              f"{out['mean_push']*1000:>9.1f}mm", flush=True)

    print(f"\n{'='*80}\n")

    # 判定：哪些扰动落在「BC-T 会崩」区间
    print("哪些扰动能让 BC-T 明显退化（有残差发挥空间）：")
    candidates = []
    for name, out in report.items():
        if name == "baseline":
            continue
        drop = base["rate"] - out["rate"]
        if 0.10 <= drop <= 0.45:
            candidates.append((name, out["rate"], drop))
            print(f"  ✓ {name:<26} BC-T {out['rate']:.0%}（掉 {drop:.0%}）")
        elif drop > 0.45:
            print(f"  ✗ {name:<26} BC-T {out['rate']:.0%}（掉 {drop:.0%}）— 太大，残差也救不了")
    if not candidates:
        print("  未找到合适区间 —— 需扩大扫描范围")
    print(f"{'='*80}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
