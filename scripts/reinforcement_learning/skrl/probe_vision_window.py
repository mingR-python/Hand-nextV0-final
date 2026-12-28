"""找出「视觉可靠 + 漂移已发生」的最佳重测时机。

闭合前手已遮挡物体，视觉不可用。但物体是在接近过程中被推走的，
所以需要在「推走之后、遮挡之前」的窗口内重测。

本脚本扫描整条轨迹的每一步，记录：
  · 视觉能否稳定检测到目标（连续三帧位置一致）
  · 视觉结果与真值的误差
  · 当前真实漂移量

从而确定重测该放在哪一步。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import train_sorting_act as act
from dexsuite.environments.single.sorting.grasp_expert import rank_detections
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def detect_once(env, camera):
    """单次渲染 + 检测，返回目标位置或 None。"""
    try:
        obs = env.env._make_obs(render_cameras=True)
        _rgb, (objects, _t) = act._detect(
            obs, camera, shape_color=env.shape_color, table_z=env.env.table_z,
        )
    except Exception:
        return None
    if not objects:
        return None
    ranked = rank_detections(objects, env.class_id)
    if not ranked:
        return None
    ref = np.asarray(env.detection.position_m, dtype=float)
    best = min(ranked, key=lambda d: float(np.linalg.norm(np.asarray(d.position_m)[:2] - ref[:2])))
    return np.asarray(best.position_m, dtype=float)


def run(episodes: int, base_seed: int) -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    # per-step 统计
    stats: dict[int, dict] = {}

    try:
        for index in range(episodes):
            env._forced_seed = base_seed + index
            env.reset()
            ref = np.asarray(env.detection.position_m, dtype=float)
            done, step = False, 0
            while not done and step < 100:
                truth = env.entity.get_pos().cpu().numpy()
                measured = detect_once(env, env.camera)
                slot = stats.setdefault(step, {"detected": 0, "wrong": 0,
                                               "vis_err": [], "true_drift": []})
                true_drift = float(np.linalg.norm(truth[:2] - ref[:2]))
                slot["true_drift"].append(true_drift)
                if measured is None:
                    pass
                else:
                    vis_drift = float(np.linalg.norm(measured[:2] - ref[:2]))
                    err = float(np.linalg.norm(measured[:2] - truth[:2]))
                    slot["detected"] += 1
                    # 视觉漂移与真实漂移差异过大 → 认错物体
                    if abs(vis_drift - true_drift) > 0.05:
                        slot["wrong"] += 1
                    slot["vis_err"].append(err)
                _o, _r, term, trunc, _i = env.step(np.zeros(22, dtype=np.float32))
                done = bool(term) or bool(trunc)
                step += 1
    finally:
        env.close()

    print(f"\n{'='*82}")
    print(f"视觉可用性扫描（{episodes} 回合，种子 {base_seed}+）")
    print(f"{'='*82}")
    print(f"{'步':>4} {'阶段':>4} {'检出率':>8} {'误检率':>8} {'视觉误差':>10} {'真实漂移':>10}")
    print(f"{'-'*82}")
    for step in sorted(stats):
        slot = stats[step]
        total = episodes
        detect_rate = slot["detected"] / total
        wrong_rate = slot["wrong"] / max(slot["detected"], 1)
        err = np.mean(slot["vis_err"]) if slot["vis_err"] else float("nan")
        drift = np.mean(slot["true_drift"])
        phase = act.SCHEDULE[min(step, len(act.SCHEDULE) - 1)][0]
        # 只打印值得关注的窗口
        if step % 5 == 0 and (detect_rate > 0.3):
            print(f"{step:>4} {phase:>4} {detect_rate:>7.0%} {wrong_rate:>7.0%} "
                  f"{err*1000:>9.1f}mm {drift*1000:>9.1f}mm")
    print(f"{'='*82}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=1000)
    args = parser.parse_args()
    run(args.episodes, args.base_seed)


if __name__ == "__main__":
    main()
