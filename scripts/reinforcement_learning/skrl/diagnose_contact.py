"""诊断接触模式：失败回合到底哪几根手指碰到了物体。

成功判定要求「拇指 + 至少一根对向指」。失败回合如果在闭合末已抓住，
但接触位不满足对指组合，说明是夹持几何问题，不是定位或 IK 问题。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

BITS = {"th": 1, "mf": 2, "ff": 4, "rf": 8}


def decode(mask: int) -> str:
    names = [name for name, bit in BITS.items() if mask & bit]
    return "+".join(names) if names else "none"


def run(episodes: int, base_seed: int) -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=True)
    rows = []
    try:
        for index in range(episodes):
            env._forced_seed = base_seed + index
            env.reset()
            done, info, step = False, {}, 0
            close_masks, lift_masks = [], []
            lifts = []
            while not done:
                phase = act.SCHEDULE[min(step, len(act.SCHEDULE) - 1)][0]
                _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
                mask = int(info["contacts"])
                if phase == 2:
                    close_masks.append(mask)
                if phase >= 3:
                    lift_masks.append(mask)
                lifts.append(float(info["lift_m"]))
                done = bool(term) or bool(trunc)
                step += 1
            rows.append({
                "success": bool(info.get("success")),
                "class_id": int(info.get("class_id", -1)),
                "close_masks": close_masks,
                "lift_masks": lift_masks,
                "peak": float(max(lifts)) if lifts else 0.0,
            })
    finally:
        env.close()

    print(f"\n{'='*74}")
    print(f"接触模式诊断（{episodes} 回合，robust IK，零残差）")
    print(f"{'='*74}")

    for label in ("成功", "失败"):
        subset = [r for r in rows if r["success"] == (label == "成功")]
        if not subset:
            continue
        print(f"\n{label}（{len(subset)} 回合）")
        # 闭合阶段主导接触模式
        close_counter = Counter()
        for r in subset:
            if r["close_masks"]:
                # 取该阶段最常出现的掩码
                close_counter.update(r["close_masks"])
        top = close_counter.most_common(5)
        print("  闭合阶段接触分布（步数）：")
        for mask, count in top:
            print(f"    {decode(mask):<12} {count:>4} 步")

        lift_counter = Counter()
        for r in subset:
            if r["lift_masks"]:
                lift_counter.update(r["lift_masks"])
        print("  抬升阶段接触分布（步数）：")
        for mask, count in lift_counter.most_common(5):
            print(f"    {decode(mask):<12} {count:>4} 步")

    print(f"\n--- 按形状 ---")
    by_class = defaultdict(lambda: {"ok": 0, "bad": 0, "peaks": []})
    for r in rows:
        slot = by_class[r["class_id"]]
        slot["ok" if r["success"] else "bad"] += 1
        slot["peaks"].append(r["peak"])
    for class_id in sorted(by_class):
        s = by_class[class_id]
        total = s["ok"] + s["bad"]
        print(f"  形状 {class_id}: {s['ok']}/{total}  峰值抬升均值 {np.mean(s['peaks']):.4f}m")
    print(f"{'='*74}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=1000)
    args = parser.parse_args()
    run(args.episodes, args.base_seed)


if __name__ == "__main__":
    main()
