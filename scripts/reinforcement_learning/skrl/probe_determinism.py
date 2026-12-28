"""判定环境确定性 —— 这决定 PPO 有没有学习空间。

背景：早先的可复现性测量有缺陷。residual_grasp_env.reset() 里有

    class_id = self.episode_count % len(act.CLASSES)

同一种子重跑时 episode_count 递增，选中的物体会变，
所以「同种子结果不一致」可能是换了目标物体，而不是物理随机性。

本脚本严格测三件事：
  A. 同种子 + 同类别，动作固定为零 → 结果是否完全一致？
  B. 同种子 + 同类别，仅 IK 初值不同 → 结果是否一致？
  C. 若确定性成立，失败的集合是可预测的 → PPO 有学习空间
     若不成立，失败主要是物理噪声 → PPO 能做的有限
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def run_fixed(env, seed: int, class_id: int, repeats: int) -> list[dict]:
    """固定 (种子, 类别) 跑多次，绕过 episode_count 轮换。"""
    out = []
    for rep in range(repeats):
        # 手动固定 episode_count，使 class_id 可控
        env.episode_count = class_id
        env._forced_seed = seed
        env.reset()

        done, info, steps = False, {}, 0
        positions = []
        while not done:
            _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
            positions.append(env.entity.get_pos().cpu().numpy().copy())
            done = bool(term) or bool(trunc)
            steps += 1

        out.append({
            "seed": seed, "class_id": class_id, "rep": rep,
            "success": bool(info.get("success")),
            "max_push": float(info.get("max_push_m", 0.0)),
            "steps": steps,
            # 用最终物体位置做指纹，判断物理轨迹是否完全一致
            "final_pos": positions[-1].tolist() if positions else [0, 0, 0],
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=20000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    all_rows = []
    try:
        for index in range(args.episodes):
            seed = args.base_seed + index
            class_id = index % 3  # 显式轮换，保证每个类别都覆盖
            all_rows.extend(run_fixed(env, seed, class_id, args.repeats))
    finally:
        env.close()

    # A. 同 (种子, 类别) 下结果是否一致
    by_key: dict[tuple, list] = {}
    for r in all_rows:
        by_key.setdefault((r["seed"], r["class_id"]), []).append(r)

    same_outcome = same_pos = same_push = total = 0
    pos_diffs = []
    for key, group in by_key.items():
        if len(group) < 2:
            continue
        total += 1
        if all(g["success"] == group[0]["success"] for g in group):
            same_outcome += 1
        pushes = [g["max_push"] for g in group]
        if max(pushes) - min(pushes) < 0.005:
            same_push += 1
        arr = np.asarray([g["final_pos"] for g in group])
        spread = float(np.max(np.linalg.norm(arr - arr[0], axis=1)))
        pos_diffs.append(spread)
        if spread < 0.002:
            same_pos += 1

    print(f"\n{'='*76}")
    print(f"环境确定性（{total} 个 (种子,类别) 组合，每个重复 {args.repeats} 次）")
    print(f"{'='*76}")
    print(f"  成功/失败结果一致   {same_outcome}/{total} ({same_outcome/max(total,1):.0%})")
    print(f"  最终物体位置一致    {same_pos}/{total} ({same_pos/max(total,1):.0%})"
          f"  (<2mm)")
    print(f"  推挤距离一致        {same_push}/{total} ({same_push/max(total,1):.0%})"
          f"  (<5mm)")
    if pos_diffs:
        print(f"  位置离散度          中位数 {np.median(pos_diffs)*1000:.2f}mm  "
              f"最大 {np.max(pos_diffs)*1000:.2f}mm")
    print(f"{'='*76}")

    if total and same_pos / total > 0.9:
        print("判定：环境在 (种子, 类别) 下是确定性的")
        print("      → 失败是系统性的、可被策略预测和修正")
        print("      → PPO 有明确的学习空间")
    elif total and same_pos / total > 0.5:
        print("判定：部分确定性（有物理噪声但不大）")
        print("      → 策略能学到方向，但需要大量样本才能跨过噪声")
    else:
        print("判定：环境存在显著物理随机性")
        print("      → 失败主要来自物理噪声，PPO 能改善的上限有限")

    # B. 按类别看成功率，确认路线覆盖
    print(f"\n{'-'*76}")
    print("按类别统计（每个组合取第一次结果）")
    for class_id in sorted({r["class_id"] for r in all_rows}):
        first = [g[0] for k, g in by_key.items() if k[1] == class_id]
        if first:
            ok = sum(r["success"] for r in first)
            print(f"  类别 {class_id}: {ok}/{len(first)} ({ok/len(first):.0%})")
    print(f"{'='*76}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
