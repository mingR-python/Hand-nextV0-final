"""验证 v2 奖励量级：成功信号是否绝对主导。

v1 的失败模式是「避开惩罚比成功更划算」，策略学成不抓。
v2 必须保证：任何「放弃抓取」的选择，回报都远低于「成功抓取」。

本脚本用零残差跑若干回合，打印各奖励分量的贡献，并检查：
  · 成功回合的总回报是否 >> 0
  · 失败回合的总回报是否 < 成功回合
  · 若把推开惩罚完全去掉，成功回合的回报变化多少
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import scripts.reinforcement_learning.skrl.residual_grasp_env as rge
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def run(episodes: int, base_seed: int) -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=True)
    rows = []
    try:
        for index in range(episodes):
            env.episode_count = index % 3
            env._forced_seed = base_seed + index
            env.reset()
            done, info, total = False, {}, 0.0
            push_total = 0.0
            stable_total = 0.0
            while not done:
                _o, reward, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
                total += float(reward)
                stable_total += rge.REWARD_STABLE if (
                    info["lift_m"] >= 0.05 and bool(info["contacts"] & 1 and info["contacts"] & 14)
                ) else 0.0
                push = info["push_m"]
                opposed = bool(info["contacts"] & 1 and info["contacts"] & 14)
                if push > rge.OBJECT_PUSH_TOLERANCE_M and not opposed:
                    push_total -= min(rge.PENALTY_PUSH_DENSE,
                                      rge.PENALTY_PUSH_PER_M * (push - rge.OBJECT_PUSH_TOLERANCE_M))
                done = bool(term) or bool(trunc)
            rows.append({
                "success": bool(info.get("success")),
                "return": total, "push_penalty": push_total,
                "stable_reward": stable_total,
                "max_push": float(info.get("max_push_m", 0.0)),
                "class_id": int(info.get("class_id", -1)),
            })
    finally:
        env.close()

    ok = [r for r in rows if r["success"]]
    bad = [r for r in rows if not r["success"]]
    n = len(rows)

    print(f"\n{'='*72}")
    print(f"v2 奖励量级检查（{n} 回合零残差，成功 {len(ok)}）")
    print(f"{'='*72}")

    def line(label, subset):
        if not subset:
            print(f"{label}: 无样本")
            return
        print(f"\n{label}（{len(subset)} 回合）")
        print(f"  回合总回报    {np.mean([r['return'] for r in subset]):>9.2f}")
        print(f"  推开惩罚贡献  {np.mean([r['push_penalty'] for r in subset]):>9.2f}")
        print(f"  稳定保持贡献  {np.mean([r['stable_reward'] for r in subset]):>9.2f}")
        print(f"  最大推开      {np.mean([r['max_push'] for r in subset])*1000:>9.1f} mm")

    line("成功", ok)
    line("失败", bad)

    print(f"\n{'-'*72}")
    if ok and bad:
        ok_ret = np.mean([r["return"] for r in ok])
        bad_ret = np.mean([r["return"] for r in bad])
        print(f"关键检查：成功回报 {ok_ret:.2f} vs 失败回报 {bad_ret:.2f}")
        print(f"          差距 {ok_ret - bad_ret:.2f}")
        if ok_ret > bad_ret + 50:
            print("  ✓ 成功信号绝对主导 —— v1 的「学会不抓」问题应已修复")
        elif ok_ret > bad_ret:
            print("  ~ 成功回报更高但差距不够大，策略可能仍偏向保守")
        else:
            print("  ✗ 成功回报不高于失败 —— 奖励设计仍有问题")

        # 若去掉推开惩罚，成功回报变化
        ok_pen = np.mean([r["push_penalty"] for r in ok])
        print(f"\n  成功回合的推开惩罚平均 {ok_pen:.3f}（应接近 0）")
        if abs(ok_pen) < 1.0:
            print("  ✓ 新阈值 40mm 不再惩罚正常抓取")
        else:
            print("  ✗ 仍在惩罚成功回合，阈值需再放宽")
    print(f"{'='*72}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=50000)
    args = parser.parse_args()
    run(args.episodes, args.base_seed)


if __name__ == "__main__":
    main()
