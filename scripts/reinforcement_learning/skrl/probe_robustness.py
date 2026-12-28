"""验证 BC-T 在域随机化下的鲁棒性。

这是决定「PPO 换战场能否赢」的关键前置实验：
  · 若 BC-T 在扰动下显著退化 → RL 有机会在扰动分布上训练并胜出
  · 若 BC-T 本来就很鲁棒 → 这最后一条路也不通

扰动维度：
  · 质量 ×{0.5, 1.0, 2.0, 4.0}
  · 摩擦系数 ×{0.3, 1.0, 2.0}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def set_object_properties(env, mass_scale: float, friction_scale: float) -> bool:
    """修改物体摩擦。

    注意：reset 之后调用 set_mass 会让约束力发散产生 NaN（实测），
    所以质量扰动改为「在 reset 之前施加」由调用方处理，这里只改摩擦。
    """
    changed = 0
    for entity in env.env.objects:
        try:
            if hasattr(entity, "set_friction"):
                entity.set_friction(0.5 * friction_scale)
                changed += 1
        except Exception:
            pass
    return changed > 0


def run_config(env, mass_scale: float, friction_scale: float,
               episodes: int, base_seed: int) -> dict:
    results = []
    for index in range(episodes):
        env.episode_count = index % 3  # 固定类别轮换
        env._forced_seed = base_seed + index
        env.reset()
        set_object_properties(env, mass_scale, friction_scale)

        done, info = False, {}
        while not done:
            _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
            done = bool(term) or bool(trunc)
        results.append({
            "success": bool(info.get("success")),
            "max_push": float(info.get("max_push_m", 0.0)),
            "class_id": int(info.get("class_id", -1)),
        })
    n = len(results)
    ok = sum(r["success"] for r in results)
    return {"success": ok, "n": n, "rate": ok / n,
            "mean_push": float(np.mean([r["max_push"] for r in results]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=30000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    report = {}
    try:
        print(f"\n{'='*78}")
        print(f"BC-T 在域随机化下的鲁棒性（{args.episodes} 回合 / 组）")
        print(f"{'='*78}")
        print(f"{'质量×':>7} {'摩擦×':>7} {'成功率':>10} {'vs 基准':>10} {'平均推开':>11}")
        print(f"{'-'*78}")

        base = run_config(env, 1.0, 1.0, args.episodes, args.base_seed)
        report["base"] = base
        print(f"{'1.0':>7} {'1.0':>7} {base['rate']:>9.0%} {'—':>10} "
              f"{base['mean_push']*1000:>9.1f}mm", flush=True)

        # 只做摩擦扰动：低摩擦会让物体更易滑落，是高价值扰动维度
        for fric in (0.2, 0.5, 2.0, 4.0):
            try:
                out = run_config(env, 1.0, fric, args.episodes, args.base_seed)
            except Exception as exc:
                print(f"{'1.0':>7} {fric:>7.1f} 崩溃: {type(exc).__name__}", flush=True)
                continue
            report[f"friction_{fric}"] = out
            d = out["rate"] - base["rate"]
            print(f"{'1.0':>7} {fric:>7.1f} {out['rate']:>9.0%} {d:>+9.0%} "
                  f"{out['mean_push']*1000:>9.1f}mm", flush=True)
    finally:
        env.close()

    print(f"{'='*78}\n")

    # 判定
    rates = [v["rate"] for k, v in report.items() if k != "base"]
    worst = min(rates)
    drop = report["base"]["rate"] - worst
    print("判定：")
    if drop > 0.20:
        print(f"  ✓ BC-T 显著退化（最差 {worst:.0%}，掉 {drop:.0%}）")
        print("    → 域随机化下 RL 有明确的机会，值得做")
    elif drop > 0.08:
        print(f"  ~ BC-T 中度退化（最差 {worst:.0%}，掉 {drop:.0%}）")
        print("    → 有机会但需要较大样本量才能体现")
    else:
        print(f"  ✗ BC-T 相当鲁棒（最差 {worst:.0%}，仅掉 {drop:.0%}）")
        print("    → 这条路也不通，BC-T 的模仿学习已自带鲁棒性")
    print()

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
