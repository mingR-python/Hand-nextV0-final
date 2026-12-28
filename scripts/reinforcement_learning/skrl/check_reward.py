"""检查 HandV1 新奖励的量级：推开惩罚是否与实际失败对应。

如果奖励设计正确，成功回合的推开惩罚应接近 0，失败回合应显著为负。
否则 PPO 学不到正确信号。
"""

from __future__ import annotations

import argparse

import numpy as np

from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def run(episodes: int, base_seed: int) -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    rows = []
    try:
        for index in range(episodes):
            env._forced_seed = base_seed + index
            env.reset()
            done, info, step = False, {}, 0
            total_reward = 0.0
            push_rewards = []
            base_rewards = []
            while not done:
                _o, reward, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
                reward = float(reward)
                total_reward += reward
                # 单独算推开惩罚贡献
                push = info["push_m"]
                opposed = bool(info["contacts"] & 1 and info["contacts"] & 14)
                if push > 0.012 and not opposed:
                    pen = min(1.0, 8.0 * (push - 0.012))
                    push_rewards.append(-pen)
                base_rewards.append(reward)
                done = bool(term) or bool(trunc)
                step += 1

            rows.append({
                "success": bool(info.get("success")),
                "class_id": int(info.get("class_id", -1)),
                "total_reward": total_reward,
                "push_penalty": sum(push_rewards),
                "max_push": float(info.get("max_push_m", 0.0)),
                "n_push_steps": len(push_rewards),
                "steps": step,
            })
    finally:
        env.close()

    n = len(rows)
    ok = [r for r in rows if r["success"]]
    bad = [r for r in rows if not r["success"]]
    print(f"\n{'='*80}")
    print(f"奖励量级检查（{n} 回合，零残差）  成功 {len(ok)}/{n}")
    print(f"{'='*80}")

    def stat(label, subset):
        if not subset:
            print(f"{label}: 无样本")
            return
        print(f"\n{label}（{len(subset)} 回合）")
        print(f"  回合总回报        mean={np.mean([r['total_reward'] for r in subset]):>8.2f}")
        print(f"  推开惩罚合计      mean={np.mean([r['push_penalty'] for r in subset]):>8.2f}")
        print(f"  最大推开距离      mean={np.mean([r['max_push'] for r in subset])*1000:>8.1f} mm")
        print(f"  受罚步数          mean={np.mean([r['n_push_steps'] for r in subset]):>8.1f}")

    stat("成功", ok)
    stat("失败", bad)

    if ok and bad:
        gap = np.mean([r["push_penalty"] for r in ok]) - np.mean([r["push_penalty"] for r in bad])
        print(f"\n{'─'*80}")
        print(f"成功与失败的推开惩罚差：{gap:.2f}")
        print("→ 差异越大，PPO 越容易学到「别推开物体」" if gap > 0.5
              else "→ 差异太小，PPO 难以从推开惩罚中获得梯度信号")
        print(f"{'─'*80}")
    print(f"{'='*80}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=1000)
    args = parser.parse_args()
    run(args.episodes, args.base_seed)


if __name__ == "__main__":
    main()
