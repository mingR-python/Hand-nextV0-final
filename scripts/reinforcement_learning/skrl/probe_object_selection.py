"""验证：选哪件物体，抓取成功率是否不同？

═══════════════════════════════════════════════════════════════
为什么查这个
═══════════════════════════════════════════════════════════════

`grasp_expert.rank_detections` 的选择规则是**硬编码**的：

    sorted(candidates, key=lambda item: (x-0.36)^2 + (y-0.03)^2)

永远挑离固定点 (0.36, 0.03) 最近的那一件。这是写死的启发式。

而同类有 3 件物体，分布在不同位置。某些位置可能：
  · 靠近机械臂基座 → 可达性差
  · 靠近其他物体 → 接近时容易碰到别的
  · 靠近桌面边缘 → 相机视野边缘，定位差

若「选哪件」对成功率有显著影响，那么这就是 RL 该介入的**决策层**，
而且决策空间是离散的（3 选 1 或 9 选 1），不受 ±2cm 残差限制。

═══════════════════════════════════════════════════════════════
本脚本测量
═══════════════════════════════════════════════════════════════

对每个场景，把同类 3 件物体分别作为目标各跑一次，
统计不同「选择」下的成功率差异，以及成功率与几何特征的关系。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dexsuite.environments.single.sorting.grasp_expert import (
    grasp_contacts, match_reference, rank_detections,
)
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def force_target(env, detection, entity) -> None:
    """强制指定目标物体（绕过 rank_detections 的默认选择）。"""
    env.detection = detection
    env.entity = entity
    env.origin = act_visual_origin(env, detection.position_m, env.class_id)


def act_visual_origin(env, position, class_id):
    from scripts import train_sorting_act as act
    from dexsuite.environments.single.sorting.layout import CLASSES
    origin = np.asarray(position, dtype=np.float32).copy()
    center_z = env.env.table_z + CLASSES[class_id].height / 2
    origin[2] = np.clip(origin[2], center_z - 0.003, center_z + 0.003)
    import torch
    return torch.as_tensor(origin, dtype=torch.float32, device=env.device)


def run_one(env, seed: int, class_id: int, pick_index: int, verbose=False) -> dict:
    """在给定场景下，选第 pick_index 件同类物体作为目标跑一回合。"""
    env.episode_count = class_id
    env._forced_seed = seed
    env.reset()

    # 取该场景里所有同类候选（按默认排序）
    from scripts import train_sorting_act as act
    _rgb, (objects, _t) = act._detect(
        env._last_obs, env.camera, shape_color=env.shape_color, table_z=env.env.table_z,
    )
    candidates = rank_detections(objects, class_id)
    if not candidates:
        return {"valid": False}

    if pick_index >= len(candidates):
        return {"valid": False}

    chosen = candidates[pick_index]
    entity = match_reference(env.env, chosen)
    if entity is None:
        return {"valid": False}

    # 重新计算轨迹（因为 origin 变了）
    force_target(env, chosen, entity)
    prediction = env.predictions[class_id]
    for index, ((phase, progress), row) in enumerate(zip(act.SCHEDULE, prediction, strict=True)):
        env.base_wrist[index] = row[:3] + act.blend_origin(env.home, env.origin, phase, progress)
        env.base_fingers[index] = row[3:]

    env.obj_initial_xy = entity.get_pos().cpu().numpy()[:2].copy()
    env.z0 = float(entity.get_pos()[2])

    done, info = False, {}
    while not done:
        _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
        done = bool(term) or bool(trunc)

    pos = np.asarray(chosen.position_m, dtype=float)
    base_dist = float(np.linalg.norm(pos[:2]))  # 到世界原点（机械臂基座）的距离
    ref_dist = float(np.hypot(pos[0] - 0.36, pos[1] - 0.03))  # 到硬编码参考点的距离

    return {
        "valid": True,
        "success": bool(info.get("success")),
        "push": float(info.get("max_push_m", 0.0)),
        "class_id": class_id,
        "pick_index": pick_index,
        "n_candidates": len(candidates),
        "pos": pos.tolist(),
        "base_dist": base_dist,
        "ref_dist": ref_dist,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=25, help="场景数")
    parser.add_argument("--base-seed", type=int, default=130000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)

    print(f"\n{'='*78}")
    print(f"物体选择的影响（{args.seeds} 个场景 × 3 类 × 3 件）")
    print(f"{'='*78}")

    rows = []
    try:
        for i in range(args.seeds):
            seed = args.base_seed + i
            for class_id in range(3):
                for pick_index in range(3):
                    r = run_one(env, seed, class_id, pick_index)
                    if r.get("valid"):
                        rows.append(r)
    finally:
        env.close()

    if not rows:
        print("没有有效样本")
        return

    print(f"有效样本 {len(rows)}\n")

    # 1. 按选择序号统计
    print(f"{'选择序号':<12} {'样本':>6} {'成功率':>10}")
    print(f"{'-'*78}")
    for pick_index in range(3):
        sub = [r for r in rows if r["pick_index"] == pick_index]
        if sub:
            ok = sum(r["success"] for r in sub)
            print(f"第 {pick_index+1} 件{'':<6} {len(sub):>6} {ok/len(sub):>9.0%}")

    # 2. 按类别统计
    print(f"\n{'类别':<12} {'样本':>6} {'成功率':>10}")
    print(f"{'-'*78}")
    for class_id in range(3):
        sub = [r for r in rows if r["class_id"] == class_id]
        if sub:
            ok = sum(r["success"] for r in sub)
            print(f"类别 {class_id}{'':<6} {len(sub):>6} {ok/len(sub):>9.0%}")

    # 3. 成功率 vs 几何特征（最关键：是否有可学信号）
    print(f"\n{'-'*78}")
    print("成功率与几何特征的关系（分档）")
    print(f"{'-'*78}")
    for name, key, edges in (
        ("到基座距离(m)", "base_dist", (0.0, 0.25, 0.35, 0.45, 0.60)),
        ("到参考点距离(m)", "ref_dist", (0.0, 0.05, 0.10, 0.20, 0.40)),
    ):
        print(f"\n  {name}:")
        for lo, hi in zip(edges[:-1], edges[1:]):
            sub = [r for r in rows if lo <= r[key] < hi]
            if len(sub) >= 8:
                ok = sum(r["success"] for r in sub)
                print(f"    [{lo:.2f},{hi:.2f})  {len(sub):>4} 例  成功 {ok/len(sub):>5.0%}")

    # 4. 判定
    print(f"\n{'='*78}")
    rates = []
    for pick_index in range(3):
        sub = [r for r in rows if r["pick_index"] == pick_index]
        if len(sub) >= 10:
            rates.append(sum(r["success"] for r in sub) / len(sub))
    if len(rates) >= 2:
        spread = max(rates) - min(rates)
        print(f"不同选择序号的成功率极差：{spread:.0%}")
        if spread > 0.12:
            print("  ✓ 选哪件物体显著影响成功率 —— RL 在决策层有明确价值")
        elif spread > 0.05:
            print("  ~ 有影响但不显著")
        else:
            print("  ✗ 选哪件影响不大 —— 决策层也没多少空间")

    # 几何相关性
    if len(rows) >= 30:
        succ = np.array([r["success"] for r in rows], dtype=float)
        for key, label in (("base_dist", "到基座距离"), ("ref_dist", "到参考点距离")):
            vals = np.array([r[key] for r in rows])
            if vals.std() > 1e-6:
                corr = float(np.corrcoef(vals, succ)[0, 1])
                strength = "强" if abs(corr) > 0.3 else ("中" if abs(corr) > 0.15 else "弱")
                print(f"  {label} 与成功率的相关系数 {corr:+.3f}（{strength}相关）")
    print(f"{'='*78}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
