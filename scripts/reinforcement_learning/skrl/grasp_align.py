"""HandV1 核心修复：接近过程把物体推走后的闭环补救。

═══════════════════════════════════════════════════════════════
诊断结论（30 回合实测，脚本见 diagnose_*.py）
═══════════════════════════════════════════════════════════════

按「闭合前物体水平漂移量」分组，规律完全二分：

    成功回合漂移   0.0 – 8.8 mm
    失败回合漂移   16 / 62 / 66 / 81 / 124 / 179 / 203 mm

也就是说：失败 = 机械臂在接近阶段把物体推走了。

这条因果链解释了此前所有看似无关的现象：
  · 失败回合「抬升阶段 276 步无任何接触」——物体已被推离，手在抓空气
  · 失败回合「拇指没碰到」接触模式是 mf/mf+ff——物体卡在指侧
  · 失败回合「物体-TCP 相对向量 std 达 107/94 mm」——位置已不可预测
  · 失败回合 IK 失败 41~94 步——那是撞到物体后的结果，不是原因
  · 残差 PPO 200k 只涨 3pp——残差幅度 2 cm，而物体已漂 20 cm，量级不匹配

═══════════════════════════════════════════════════════════════
修复策略
═══════════════════════════════════════════════════════════════

接近阶段结束、闭合之前，重新用视觉测量物体：

  · 漂移 < 12 mm   → 原轨迹可信，直接闭合（当前 77% 的回合走这条路）
  · 漂移 ≥ 12 mm   → 物体已被推开，重建剩余轨迹后再闭合

视觉测量精度实测 8.8 mm（开局），足以支撑这个判断。
"""

from __future__ import annotations

import numpy as np
import torch

from scripts import train_sorting_act as act
from dexsuite.environments.single.sorting.grasp_expert import rank_detections

# 判定「物体被推走」的漂移阈值（米）
# 取自实测分布：成功回合最大 8.8mm，失败回合最小 16mm
DRIFT_THRESHOLD_M = 0.012
# 重测时，与开局检测位置的最大允许偏差（超过则可能认错物体）
MAX_REACQUIRE_DIST_M = 0.30
# 重建轨迹的最大修正步数
MAX_REBUILD_STEPS = 20


def reacquire_object(env, camera) -> tuple[np.ndarray | None, float]:
    """用当前帧重新定位目标物体，返回 (位置, 相对开局估计的漂移量)。

    注意：残差环境用 env.step(..., render_cameras=False) 跑物理，
    `env._last_obs` 里没有相机帧。这里必须显式渲染一帧再检测。
    """
    try:
        # 关闭物理推进，只取当前场景的相机帧
        obs_with_cameras = env.env._make_obs(render_cameras=True)
        _rgb, (objects, _targets) = act._detect(
            obs_with_cameras, camera,
            shape_color=env.shape_color, table_z=env.env.table_z,
        )
    except Exception:
        return None, -1.0

    if not objects:
        return None, -1.0

    ranked = rank_detections(objects, env.class_id)
    if not ranked:
        return None, -1.0

    reference = np.asarray(env.detection.position_m, dtype=float)
    best = min(ranked, key=lambda d: float(np.linalg.norm(np.asarray(d.position_m)[:2] - reference[:2])))
    position = np.asarray(best.position_m, dtype=np.float64)
    drift = float(np.linalg.norm(position[:2] - reference[:2]))

    if drift > MAX_REACQUIRE_DIST_M:
        return None, drift  # 超出合理范围，判为认错物体

    return position, drift


def rebuild_tail(env, new_position: np.ndarray) -> dict:
    """物体被推开后，以新位置重建「闭合 → 抬升 → 保持」的目标序列。

    只改 base_wrist 与 base_fingers 的剩余部分，已经走过的步骤不动。
    """
    new_origin = act.visual_origin(env.env, new_position, env.class_id)
    delta = new_origin - env.origin  # 需要补偿的位移
    start = env.step_idx
    if start >= env.max_steps:
        return {"rebuilt": False, "reason": "已到轨迹末尾"}

    # 保留预测的相对动作，把落点平移到新位置
    for index in range(start, env.max_steps):
        phase, progress = act.SCHEDULE[index]
        # 新原点的插值基准（阶段 0 才是插值，之后直接用原点）
        new_base = act.blend_origin(env.home, new_origin, phase, progress)
        old_base = act.blend_origin(env.home, env.origin, phase, progress)
        env.base_wrist[index] = env.base_wrist[index] + (new_base - old_base)

    env.origin = new_origin
    env.detection.position_m = list(new_position)
    return {"rebuilt": True, "shift_m": float(delta.norm()),
            "delta": delta.cpu().numpy().tolist(), "from_step": start}


def close_loop_check(env, camera) -> dict:
    """闭合前的闭环检查：视觉重测 → 判断是否需重建轨迹。

    返回诊断字典，训练时可作为观测特征，评估时可作统计。
    """
    position, drift = reacquire_object(env, camera)

    if position is None:
        return {"measured": False, "drift_m": drift, "action": "none",
                "rebuilt": False}

    if drift < DRIFT_THRESHOLD_M:
        return {"measured": True, "drift_m": drift, "action": "keep",
                "rebuilt": False, "position": position.tolist()}

    info = rebuild_tail(env, position)
    return {"measured": True, "drift_m": drift, "action": "rebuild",
            **info, "position": position.tolist()}
