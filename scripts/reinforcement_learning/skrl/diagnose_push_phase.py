"""推挤发生在哪个阶段？这决定残差 PPO 有没有用武之地。

关键问题：
  · 若推挤发生在「闭合」(phase 2) → 抓取姿态错，需要更好的 grasp pose，
    残差（改腕部位置）理论上能修。
  · 若推挤发生在「接近下探」(phase 0/1) → 手/臂撞到物体，
    需要绕开物体的路径规划，2cm 残差可能不够。
  · 若推挤发生在「抬升」(phase 3) → 物体被带飞，与抓取无关。

同时测：同一个种子重复跑，推挤是否可复现（决定它是几何问题还是随机性）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

PHASE_NAMES = ("接近", "下降", "闭合", "抬升", "保持")


def run_episode(env, seed: int, repeat: int = 0) -> dict:
    """跑一个回合，逐阶段记录物体位移。"""
    env._forced_seed = seed
    env.reset()
    initial = env.entity.get_pos().cpu().numpy().copy()

    per_phase_push = [0.0] * 5
    prev = initial[:2].copy()
    done, info, step = False, {}, 0
    while not done:
        phase = act.SCHEDULE[min(step, len(act.SCHEDULE) - 1)][0]
        _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
        now = env.entity.get_pos().cpu().numpy()[:2]
        # 累计每个阶段的位移（按步累加，避免正负抵消）
        per_phase_push[phase] += float(np.linalg.norm(now - prev))
        prev = now.copy()
        done = bool(term) or bool(trunc)
        step += 1

    return {
        "seed": seed, "repeat": repeat,
        "success": bool(info.get("success")),
        "class_id": int(info.get("class_id", -1)),
        "total_push": float(info.get("max_push_m", 0.0)),
        "per_phase": per_phase_push,
        "steps": step,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--base-seed", type=int, default=20000)
    parser.add_argument("--repeat", type=int, default=2, help="每个种子重复次数，测可复现性")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    rows = []
    try:
        for index in range(args.episodes):
            seed = args.base_seed + index
            for rep in range(args.repeat):
                rows.append(run_episode(env, seed, rep))
    finally:
        env.close()

    ok = [r for r in rows if r["success"]]
    bad = [r for r in rows if not r["success"]]

    print(f"\n{'='*84}")
    print(f"推挤的阶段分布（{args.episodes} 种子 × {args.repeat} 次 = {len(rows)} 回合）")
    print(f"{'='*84}")
    print(f"成功 {len(ok)}/{len(rows)} ({len(ok)/len(rows):.0%})\n")

    print(f"{'阶段':<8} {'成功: 位移均值':>16} {'失败: 位移均值':>16} {'失败/成功倍数':>14}")
    print(f"{'-'*84}")
    for phase in range(5):
        ok_v = np.mean([r["per_phase"][phase] for r in ok]) if ok else 0.0
        bad_v = np.mean([r["per_phase"][phase] for r in bad]) if bad else 0.0
        ratio = bad_v / ok_v if ok_v > 1e-6 else float("inf")
        flag = "  ← 主因" if bad_v > 3 * ok_v and bad_v > 0.01 else ""
        print(f"{PHASE_NAMES[phase]:<8} {ok_v*1000:>14.1f}mm {bad_v*1000:>14.1f}mm "
              f"{ratio:>13.1f}×{flag}")

    # 可复现性：同种子两次结果是否一致
    print(f"\n{'-'*84}")
    print("可复现性（同种子重复）")
    by_seed: dict[int, list] = {}
    for r in rows:
        by_seed.setdefault(r["seed"], []).append(r)
    same_outcome = same_push = total = 0
    for seed, group in by_seed.items():
        if len(group) < 2:
            continue
        total += 1
        if all(g["success"] == group[0]["success"] for g in group):
            same_outcome += 1
        pushes = [g["total_push"] for g in group]
        if max(pushes) - min(pushes) < 0.01:
            same_push += 1
    if total:
        print(f"  成功/失败结果一致：{same_outcome}/{total} ({same_outcome/total:.0%})")
        print(f"  推挤距离一致(<10mm差)：{same_push}/{total} ({same_push/total:.0%})")
        if same_outcome / total > 0.85:
            print("  → 高可复现：这是几何/布局问题，不是随机性")
        else:
            print("  → 低可复现：存在随机因素，策略有机会干预")

    print(f"{'='*84}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
