"""碰撞诊断：失败是否与「目标物体周围的邻居」有关。

用户观察：很多失败来自碰撞。

物理背景：`layout.py` 里 SPAWN_GAP = 0.027（物体间最小间隙仅 27mm），
而 Allegro 手张开时跨度约 8cm —— **手的宽度超过物体间隙**。
所以接近/下探时碰到相邻物体是几何上必然的，不是偶然。

本脚本量化：
  1. 目标到最近邻居的距离 vs 成功率
  2. 停放/搬运路径上是否有邻居挡路
  3. 若关系强 → 可以用「选哪件物体」的规则解决，不需要 RL
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import train_sorting_act as act
from dexsuite.environments.single.sorting.grasp_expert import rank_detections
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def run_one(env, seed: int, class_id: int) -> dict | None:
    """跑一回合并记录目标周围邻居的几何。"""
    env.episode_count = class_id
    env._forced_seed = seed
    env.reset()

    # 场景里所有物体（含其他类别）
    _rgb, (objects, _t) = act._detect(
        env._last_obs, env.camera, shape_color=env.shape_color, table_z=env.env.table_z,
    )
    if not objects:
        return None

    target = np.asarray(env.detection.position_m, dtype=float)
    others = [np.asarray(o.position_m, dtype=float) for o in objects
              if np.linalg.norm(np.asarray(o.position_m)[:2] - target[:2]) > 1e-4]
    if not others:
        return None

    dists = [float(np.linalg.norm(o[:2] - target[:2])) for o in others]
    nearest = min(dists)
    # 有多少邻居落在「手的跨度」范围内（约 8cm 半径）
    neighbors_8cm = sum(1 for d in dists if d < 0.08)
    neighbors_12cm = sum(1 for d in dists if d < 0.12)

    # 目标到机械臂基座（世界原点）的距离
    base_dist = float(np.linalg.norm(target[:2]))

    done, info = False, {}
    while not done:
        _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
        done = bool(term) or bool(trunc)

    return {
        "seed": seed, "class_id": class_id,
        "success": bool(info.get("success")),
        "push": float(info.get("max_push_m", 0.0)),
        "nearest_neighbor": nearest,
        "neighbors_8cm": neighbors_8cm,
        "neighbors_12cm": neighbors_12cm,
        "base_dist": base_dist,
        "n_objects": len(objects),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=40)
    parser.add_argument("--base-seed", type=int, default=170000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)

    rows = []
    try:
        for i in range(args.scenes):
            seed = args.base_seed + i
            for class_id in range(3):
                r = run_one(env, seed, class_id)
                if r:
                    rows.append(r)
    finally:
        env.close()

    n = len(rows)
    ok = [r for r in rows if r["success"]]
    bad = [r for r in rows if not r["success"]]

    print(f"\n{'='*78}")
    print(f"碰撞几何诊断（{n} 次抓取，成功 {len(ok)}/{n}）")
    print(f"{'='*78}")

    def stat(label, key):
        if not ok or not bad:
            return
        a = np.array([r[key] for r in ok])
        b = np.array([r[key] for r in bad])
        print(f"  {label:<20} 成功 {a.mean():>8.4f}   失败 {b.mean():>8.4f}   "
              f"差 {b.mean()-a.mean():+.4f}")

    print("\n关键指标对比（成功 vs 失败）：")
    stat("到最近邻居距离", "nearest_neighbor")
    stat("8cm 内邻居数", "neighbors_8cm")
    stat("12cm 内邻居数", "neighbors_12cm")
    stat("到基座距离", "base_dist")

    # 分档
    print(f"\n{'-'*78}")
    print("按「到最近邻居距离」分档：")
    print(f"{'距离区间':<16} {'样本':>6} {'成功率':>10}")
    print(f"{'-'*78}")
    edges = (0.0, 0.04, 0.06, 0.08, 0.10, 0.15, 0.50)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = [r for r in rows if lo <= r["nearest_neighbor"] < hi]
        if len(sub) >= 6:
            k = sum(r["success"] for r in sub)
            print(f"[{lo:.2f},{hi:.2f}){'':<6} {len(sub):>6} {k/len(sub):>9.0%}")

    print(f"\n{'-'*78}")
    print("按「8cm 内邻居数」分档：")
    print(f"{'邻居数':<16} {'样本':>6} {'成功率':>10}")
    print(f"{'-'*78}")
    for cnt in range(0, 5):
        sub = [r for r in rows if r["neighbors_8cm"] == cnt]
        if len(sub) >= 6:
            k = sum(r["success"] for r in sub)
            print(f"{cnt:<16} {len(sub):>6} {k/len(sub):>9.0%}")

    # 相关性
    if n >= 30:
        print(f"\n{'-'*78}")
        succ = np.array([r["success"] for r in rows], dtype=float)
        for key, label in (("nearest_neighbor", "到最近邻居距离"),
                           ("neighbors_8cm", "8cm邻居数"),
                           ("base_dist", "到基座距离")):
            v = np.array([r[key] for r in rows])
            if v.std() > 1e-9:
                c = float(np.corrcoef(v, succ)[0, 1])
                tag = "强" if abs(c) > 0.3 else ("中" if abs(c) > 0.15 else "弱")
                print(f"  {label:<16} 相关系数 {c:+.3f}（{tag}相关）")

    print(f"\n{'='*78}")
    print("判读：")
    print("  · 若「到最近邻居距离」与成功率强相关 → 碰撞是主因，且可规则化解决")
    print("    （改抓取顺序：先抓周围空旷的那件）")
    print("  · 若相关性弱 → 碰撞不是主因，或与具体几何姿态有关")
    print(f"{'='*78}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
