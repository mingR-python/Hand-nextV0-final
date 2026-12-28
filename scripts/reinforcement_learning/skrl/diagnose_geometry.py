"""几何诊断：闭合瞬间，物体相对手掌/拇指的位置。

失败回合的接触模式是「中指/无名指先碰、拇指不碰」，这是典型的手掌中心
偏离物体中心。这里测量闭合时刻物体相对 TCP 的三维偏移，按成功/失败分组，
看偏差是否有系统性（可被固定偏置修正）还是随机（需要闭环）。
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def run(episodes: int, base_seed: int) -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=True)
    rows = []
    try:
        for index in range(episodes):
            env._forced_seed = base_seed + index
            env.reset()
            class_id = env.class_id
            done, info, step = False, {}, 0
            # 闭合阶段最后一步的几何
            last_close = None
            peak = 0.0
            while not done:
                phase = act.SCHEDULE[min(step, len(act.SCHEDULE) - 1)][0]
                _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
                peak = max(peak, float(info["lift_m"]))
                if phase == 2:
                    tcp = env._last_obs["state"]["gripper"]["tcp_pos"].flatten().cpu().numpy()
                    obj = env.entity.get_pos().cpu().numpy()
                    last_close = (tcp, obj)
                done = bool(term) or bool(trunc)
                step += 1
            if last_close is None:
                continue
            tcp, obj = last_close
            rows.append({
                "success": bool(info.get("success")),
                "class_id": class_id,
                "rel": obj - tcp,  # 物体相对 TCP（应接近某个固定抓取点）
                "height_diff": float(obj[2] - tcp[2]),
                "peak": peak,
            })
    finally:
        env.close()

    print(f"\n{'='*74}")
    print("闭合末「物体 - TCP」相对向量（米）")
    print(f"{'='*74}")
    for label in ("成功", "失败"):
        subset = [r for r in rows if r["success"] == (label == "成功")]
        if not subset:
            continue
        arr = np.stack([r["rel"] for r in subset])
        print(f"\n{label}（{len(subset)} 回合）")
        print(f"  相对向量均值  x={arr[:,0].mean():+.4f} y={arr[:,1].mean():+.4f} z={arr[:,2].mean():+.4f}")
        print(f"  相对向量标准差 x={arr[:,0].std():.4f} y={arr[:,1].std():.4f} z={arr[:,2].std():.4f}")
        print(f"  模长 mean={np.linalg.norm(arr,axis=1).mean():.4f} max={np.linalg.norm(arr,axis=1).max():.4f}")
        print(f"  高度差 mean={np.mean([r['height_diff'] for r in subset]):+.4f}")

    print(f"\n{'-'*74}")
    print("按形状（成功/总数，成功与失败的高度差均值）")
    by_class = defaultdict(lambda: {"ok": [], "bad": []})
    for r in rows:
        by_class[r["class_id"]]["ok" if r["success"] else "bad"].append(r["height_diff"])
    for class_id in sorted(by_class):
        s = by_class[class_id]
        total = len(s["ok"]) + len(s["bad"])
        line = f"  形状 {class_id}: {len(s['ok'])}/{total}"
        if s["ok"]:
            line += f"  成功高度差 {np.mean(s['ok']):+.4f}"
        if s["bad"]:
            line += f"  失败高度差 {np.mean(s['bad']):+.4f}"
        print(line)
    print(f"{'='*74}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=1000)
    args = parser.parse_args()
    run(args.episodes, args.base_seed)


if __name__ == "__main__":
    main()
