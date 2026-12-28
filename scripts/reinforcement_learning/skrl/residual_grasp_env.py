"""BC-T 残差抓取环境（HandV1）：保留 BC-T 轨迹，RL 只学习小幅动作修正。

相对 HandV0 的改动（每一项都由实测诊断驱动，见 diagnose_*.py）：

  1. IK 多采样 + 失败恢复
     HandV0：单采样 40 次迭代，失败即冻结关节 → 后续每步连锁失败。
     实测失败回合 IK 失败 41~94 步，成功回合 0 步。
     现在用 robust_solve 多采样，失败时沿用最近可行解而非冻结。

  2. 观测带历史帧
     HandV0：单帧 125 维，看不见滑移和接触变化；BC-T 用了 8 帧。
     现在拼接最近 FRAME_STACK 帧，策略能判断「是否在滑」。

  3. 残差带门控与 L2 惩罚
     HandV0：22 维残差无任何约束，探索直接破坏已成功的抓取。
     现在残差按幅度缩放，并对大残差加惩罚，让策略只在必要时偏离 BC-T。

  4. 奖励对齐「稳定成功」
     HandV0：奖励以抬升增量为主，策略可能学会抬起来但稳不住。
     现在稳定保持占比更高，掉落实时惩罚，并惩罚 IK 失败。
"""

from __future__ import annotations

import math
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

import dexsuite as ds
from dexsuite.environments.single.sorting.grasp_expert import (
    HOLD_STEPS,
    grasp_contacts,
    match_reference,
    rank_detections,
)
from dexsuite.utils.orientation_utils import quat_mul_wxyz_torch
from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl import grasp_fixes as fix
from scripts.sorting_pick_place import CHECKPOINT, load_predictions

WRIST_RESIDUAL_M = 0.02  # 腕部残差最大 2 cm
ORIENT_RESIDUAL_RAD = 0.10  # 腕部姿态残差最大 0.1 弧度
FINGER_RESIDUAL_RAD = 0.20  # 手指残差最大 0.2 弧度
ACTION_DIM = 3 + 3 + 16  # 位置 3 + 姿态 3 + 手指 16
FRAME_STACK = 4  # 观测量历史帧数（HandV0 为 1）
FEATURE_DIM = 3 + 5 + 1 + 4 + 2  # 类别3 + 阶段5 + 进度1 + 接触4 + 抬升/保持2

# ═══════════════════════════════════════════════════════════════
# 奖励权重（HandV1 v2 —— 修正了 v1 的奖励量级失衡）
#
# v1 的问题（270 组配对数据实测）：
#   · 推开惩罚每步上限 −1.0，而抬升奖励每步只有 +0.01  → 相差 100 倍
#   · 整回合：避开惩罚可得 +44，成功只有 +10        → 策略最优解是「别碰」
#   · 阈值 12mm 低于 BC-T 自己成功时的 75 分位（11.2mm）→ 惩罚了正确行为
# 结果：PPO 学成「完全不动」，推开量压到 0mm 却抓不起来，
#       同龄对比中「推开≤12mm 时 BC-T 成功 99% vs PPO 92%」。
#
# v2 原则：成功信号必须绝对主导，推开惩罚只作为「避免灾难」的护栏，
#         而不是让策略选择不抓的理由。
# ═══════════════════════════════════════════════════════════════
REWARD_LIFT_GAIN = 2.0  # 抬升增量（下调，让成功终局更有相对权重）
REWARD_OPPOSED = 0.02  # 对指接触维持
REWARD_STABLE = 0.10  # 稳定保持每步（上调：抓住并稳住是最终目标）
REWARD_SUCCESS = 100.0  # 成功终局（大幅上调，必须远超任何惩罚）
PENALTY_TIME = 0.005  # 每步时间惩罚
PENALTY_DROP = 5.0  # 物体被碰下桌
PENALTY_RESIDUAL = 0.02  # 大残差惩罚（信任域软约束）

# ── 推开物体惩罚（护栏，不是目标）─────────────────────────────
# 目标：只惩罚「灾难级」推开，不惩罚正常抓取中的轻微接触。
OBJECT_PUSH_TOLERANCE_M = 0.040  # 40mm：覆盖 BC-T 成功例的 95 分位（32mm）
PENALTY_PUSH_PER_M = 2.0  # 每超 1 米 −2.0（10cm → −0.2，量级远小于成功 +100）
PENALTY_PUSH_DENSE = 0.20  # 每步上限 0.20，仍小于「稳定保持」的 0.10×2
PENALTY_IK_FAIL = 0.01  # IK 失败惩罚

# ── 效率奖励（HandV1 v3：让动作最简、耗能最少）─────────────────
# 依据：BC-T 是模仿人类示范训练的，会照搬示范中的低效动作。
# 实测手指累计行程在类别间差 2.5 倍（1.16 vs 2.91 rad），存在冗余。
# RL 给能耗惩罚就能压掉这些冗余，且不必牺牲成功率。
#
# 注意：这两项是「在成功基础上的优化」，权重必须远小于成功奖励(100)，
# 否则会重演 v1「为了省能耗而不抓」的错误。
EFF_FINGER_TRAVEL = 0.05  # 每弧度手指行程的惩罚
EFF_OBJECT_JERK = 0.30  # 物体轨迹抖动惩罚（每米/步²）
EFF_CARRY_SMOOTH = 0.20  # 搬运阶段物体速度变化惩罚


def rotvec_quat(rotvec: torch.Tensor) -> torch.Tensor:
    """把旋转向量（wxyz 顺序四元数）转为四元数。"""
    angle = torch.linalg.norm(rotvec)  # 旋转角
    if float(angle) < 1e-6:  # 接近零旋转
        return torch.tensor((1.0, 0.0, 0.0, 0.0), dtype=rotvec.dtype, device=rotvec.device)
    axis = rotvec / angle  # 旋转轴
    half = angle / 2.0  # 半角
    return torch.cat((torch.cos(half).reshape(1), torch.sin(half) * axis))  # (w, x, y, z)


def flat_state(obs: dict) -> np.ndarray:
    """把环境状态压成展平向量（与分拣 RL 包装器一致）。"""
    state = obs["state"]
    manip, grip, other = state["manipulator"], state["gripper"], state["other"]
    parts = [
        manip["qpos"], manip["qvel"], manip["eef_pos"], manip["eef_quat"],
        grip["qpos"], grip["qvel"], grip["tcp_pos"],
        other["sorting_object_pos"], other["sorting_target_pos"],
    ]
    values = [torch.as_tensor(part, dtype=torch.float32).reshape(-1).cpu().numpy() for part in parts]
    return np.concatenate(values).astype(np.float32)


class ResidualGraspEnv(gym.Env):
    """单次抓取尝试：BC-T 轨迹 + RL 残差。"""

    metadata = {"render_modes": []}

    def __init__(self, *, device: str = "cpu", checkpoint=CHECKPOINT,
                 task: str = "sorting_shape_color", frame_stack: int = FRAME_STACK,
                 use_robust_ik: bool = True, residual_penalty: bool = True,
                 yaw_deg: float = 0.0, residual_scale: float = 1.0, approach_gain: float = 1.0,
                 phase_gate: tuple[int, ...] | None = None,
                 perturb=None, danger_gate_m: float = 0.0,
                 efficiency_reward: bool = False):
        ds.set_device(device)  # 设置设备
        self.env = act.make_env(device=device, task=task)  # 原始分拣环境
        self.task = task  # 记录任务名
        self.shape_color = task == "sorting_shape_color"  # 形状+深浅任务使用高度带感知
        self.device = self.env.device  # 计算设备
        self.camera = self.env.camera_sys.get_camera(act.CAMERA_NAME)  # 俯视相机
        self.predictions = load_predictions(checkpoint, self.device)  # BC-T 各类别轨迹
        self.arm, self.link = act.wrist_model(self.env)  # 逆运动学模型
        self.low = torch.as_tensor(self.env.action_space.low, device=self.device)  # 动作下界
        self.high = torch.as_tensor(self.env.action_space.high, device=self.device)  # 动作上界
        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)  # 22 维残差

        self.frame_stack = max(1, int(frame_stack))  # 历史帧数
        self.use_robust_ik = bool(use_robust_ik)  # 是否启用多采样 IK
        self.residual_penalty = bool(residual_penalty)  # 是否惩罚大残差
        # 残差幅度：residual_scale 整体缩放；approach_gain 额外放大接近阶段的权限
        self.residual_scale = float(residual_scale)
        self.approach_gain = float(approach_gain)
        # 阶段门控：只在指定阶段允许残差，其余阶段强制零残差。
        # 诊断依据：推挤集中在下降(phase1, 124mm)与闭合(phase2, 85mm)，
        # 接近(phase0)只有 5mm —— 全程开放等于给策略大量无用探索维度。
        self.phase_gate = tuple(phase_gate) if phase_gate is not None else None
        self.yaw_deg = float(yaw_deg)  # HandV2 high-level discrete grasp-yaw candidate
        # 环境扰动（可选）：让 BC-T 的开环弱点暴露，给残差发挥空间
        self.perturb = perturb
        # 危险门控：只有当目标物体位移超过该阈值时，才允许残差生效。
        # 依据：配对实验显示 PPO 在 BC-T 失败的场景能把 P99 推开压低 34%，
        # 但在正常场景反而施加不必要扰动（推开 10→26mm）。
        # 状态门控让策略「只在出事时才动手」，避免弄坏好的抓取。
        self.danger_gate_m = float(danger_gate_m)
        # 效率奖励：压掉模仿示范里的冗余动作（手指行程、物体轨迹抖动）
        self.efficiency_reward = bool(efficiency_reward)
        self.prev_fingers = None  # 上一步手指目标
        self.prev_obj_vel = None  # 上一步物体速度
        # 效率指标的回合累计（供统计）
        self.total_finger_travel = 0.0
        self.total_jerk = 0.0
        self.obs_dim = self._observation_dim()  # 按当前环境实际状态维度计算
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), dtype=np.float32)
        self.episode_count = 0  # 回合计数（循环选类别/颜色）
        self.max_steps = len(act.SCHEDULE)  # 一次尝试的步数
        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)  # 历史帧缓冲
        # 诊断统计
        self.ik_calls = 0  # IK 调用次数
        self.ik_failures = 0  # IK 失败次数

    def _observation_dim(self) -> int:
        """每帧 = 展平状态 + 任务特征；观测 = 帧数 × 每帧维度。"""
        state = self.env.observation_space["state"]
        manip, grip, other = state["manipulator"], state["gripper"], state["other"]
        state_dim = sum(
            int(np.prod(space.shape))
            for space in (
                manip["qpos"], manip["qvel"], manip["eef_pos"], manip["eef_quat"],
                grip["qpos"], grip["qvel"], grip["tcp_pos"],
                other["sorting_object_pos"], other["sorting_target_pos"],
            )
        )
        return (state_dim + FEATURE_DIM) * self.frame_stack

    def _frame(self) -> np.ndarray:
        """当前单帧：展平状态 + 任务特征。"""
        base = flat_state(self._last_obs)  # 展平状态（当前任务 110 维）
        class_code = np.zeros(3, dtype=np.float32)  # 类别独热
        class_code[self.class_id] = 1.0
        phase, progress = act.SCHEDULE[min(self.step_idx, self.max_steps - 1)]  # 当前阶段与进度
        phase_code = np.zeros(5, dtype=np.float32)  # 阶段独热
        phase_code[phase] = 1.0
        contacts = self.last_contacts  # 当前接触位掩码
        contact_code = np.array([1.0 if contacts & (1 << i) else 0.0 for i in range(4)], dtype=np.float32)
        return np.concatenate((
            base, class_code, phase_code, np.array([progress], dtype=np.float32),
            contact_code,
            np.array([self.prev_lift, min(self.hold_run, HOLD_STEPS) / HOLD_STEPS], dtype=np.float32),
        )).astype(np.float32)

    def _obs_vector(self) -> np.ndarray:
        """按时间顺序拼接历史帧；不足时用最早帧填充。"""
        frames = list(self._frames)  # 时间顺序
        if not frames:
            frames = [self._frame()]
        while len(frames) < self.frame_stack:  # 不足则复制最早帧
            frames.insert(0, frames[0])
        return np.concatenate(frames).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is None and hasattr(self, "_forced_seed"):  # 支持包装器无法传 seed 的评估场景
            seed = self._forced_seed
            del self._forced_seed
        for attempt in range(20):  # 最多重采样 20 次布局
            obs, _ = self.env.reset(seed=seed if attempt == 0 else None)
            self._last_obs = obs
            _rgb, (objects, _targets) = act._detect(
                obs, self.camera, shape_color=self.shape_color, table_z=self.env.table_z,
            )
            class_id = self.episode_count % len(act.CLASSES)  # 轮换形状
            ranked = rank_detections(objects, class_id)  # 候选物体（按形状）
            if not ranked:
                continue
            detection = ranked[0]
            entity = match_reference(self.env, detection)
            if entity is None:
                continue
            break
        else:
            raise RuntimeError("残差环境无法找到可见目标物体。")

        self.episode_count += 1
        self.class_id = class_id
        self.detection, self.entity = detection, entity
        state = obs["state"]["manipulator"]
        self.home = state["eef_pos"].flatten().clone()
        self.home_quat = state["eef_quat"].flatten().clone()
        self.quat = self.home_quat  # 跟踪姿态
        self.origin = act.visual_origin(self.env, detection.position_m, class_id)
        self.set_yaw(self.yaw_deg)
        self.qpos = self.arm.get_qpos().flatten().clone()
        self.recover = fix.RecoverState(self.qpos)  # IK 失败恢复器
        self.step_idx = 0
        self.obj_initial_xy = entity.get_pos().cpu().numpy()[:2].copy()  # 物体开局水平位置
        self.obj_max_push = 0.0  # 本回合物体被推开的累计最大值
        self.z0 = float(entity.get_pos()[2])
        self.prev_lift = 0.0
        self.hold_run = 0
        self.fell = False
        self.last_contacts = 0
        self._frames.clear()
        self._frames.append(self._frame())
        if self.perturb is not None:
            self.perturb.reset()
        self.prev_fingers = None  # 效率指标复位
        self.prev_obj_vel = None
        self.total_finger_travel = 0.0
        self.total_jerk = 0.0
        return self._obs_vector(), {}

    def set_yaw(self, yaw_deg):
        self.yaw_deg = yaw_deg
        self.yaw_rad = math.radians(self.yaw_deg)
        self.prediction_rotation = torch.as_tensor(
            [[math.cos(self.yaw_rad), -math.sin(self.yaw_rad), 0.0],
             [math.sin(self.yaw_rad), math.cos(self.yaw_rad), 0.0],
             [0.0, 0.0, 1.0]], dtype=self.origin.dtype, device=self.device)
        from dexsuite.utils.orientation_utils import quat_mul_wxyz_torch, yaw_quat_wxyz_torch
        self.quat = quat_mul_wxyz_torch(yaw_quat_wxyz_torch(self.origin.new_tensor(self.yaw_rad)), self.home_quat)
        prediction = self.predictions[self.class_id]  # 该类别的 19 维动作序列
        self.base_wrist, self.base_fingers = [], []
        for (phase, progress), row in zip(act.SCHEDULE, prediction, strict=True):
            self.base_wrist.append((self.prediction_rotation @ row[:3] if yaw_deg else row[:3]) + act.blend_origin(self.home, self.origin, phase, progress))
            self.base_fingers.append(row[3:])

    def step(self, action):
        delta = torch.as_tensor(action, dtype=torch.float32, device=self.device).reshape(-1).clamp(-1, 1)
        index = min(self.step_idx, self.max_steps - 1)
        phase = act.SCHEDULE[index][0]

        # 阶段门控：门控开启时，不在允许列表内的阶段强制零残差
        if self.phase_gate is not None and phase not in self.phase_gate:
            delta = torch.zeros_like(delta)

        # 危险门控：物体还没被明显推动时，不给残差权限
        if self.danger_gate_m > 0:
            obj_now = self.entity.get_pos().cpu().numpy()[:2]
            drift = float(np.linalg.norm(obj_now - self.obj_initial_xy))
            if drift < self.danger_gate_m:
                delta = torch.zeros_like(delta)

        # 扰动：动作噪声 / 延迟（在残差进入物理之前施加）
        if self.perturb is not None:
            delta = self.perturb.on_action(delta)

        # 接近阶段（phase 0/1）正是把物体推走的阶段，允许更大的腕部修正权限
        gain = self.approach_gain if phase <= 1 else 1.0
        wrist_scale = WRIST_RESIDUAL_M * self.residual_scale * gain
        orient_scale = ORIENT_RESIDUAL_RAD * self.residual_scale * gain
        finger_scale = FINGER_RESIDUAL_RAD * self.residual_scale

        wrist = self.base_wrist[index] + delta[:3] * wrist_scale
        orientation = quat_mul_wxyz_torch(
            rotvec_quat(delta[3:6] * orient_scale), self.quat,
        )
        fingers = torch.clamp(
            self.base_fingers[index] + delta[6:] * finger_scale,
            self.low[7:], self.high[7:],
        )

        current = self.arm.get_qpos().flatten()  # 实际关节角
        qpos, ok = fix.robust_solve(self.arm, self.link, orientation, current, wrist) \
            if self.use_robust_ik else (act.solve(self.arm, self.link, orientation, current, wrist), True)
        self.ik_calls += 1
        if not ok or qpos is None:  # IK 失败
            self.ik_failures += 1
            qpos = self.recover.update(None, False)  # 沿用最近可行解而非冻结
        else:
            qpos = self.recover.update(qpos, True)

        # 扰动：物体位移（在物理推进之前改变世界状态）
        if self.perturb is not None:
            self.perturb.on_step(self, self.step_idx)

        full_action = torch.cat((qpos, fingers)).clamp(self.low, self.high)
        obs, _reward, env_terminated, env_truncated, _info = self.env.step(full_action, render_cameras=False)
        self._last_obs = obs

        lift = float(self.entity.get_pos()[2]) - self.z0
        contacts = grasp_contacts(self.env.robot.hand_ent, self.entity)
        self.last_contacts = contacts
        opposed = bool(contacts & 1 and contacts & (2 | 4 | 8))
        stable = lift >= 0.05 and opposed
        self.hold_run = self.hold_run + 1 if stable else 0

        # 物体被推开的水平位移（HandV1 核心信号）
        obj_xy = self.entity.get_pos().cpu().numpy()[:2]
        push = float(np.linalg.norm(obj_xy - self.obj_initial_xy))
        self.obj_max_push = max(self.obj_max_push, push)

        # ── 效率指标（HandV1 v3）───────────────────────────────
        # 手指行程：本步手指关节变化量
        finger_step = float((fingers - self.prev_fingers).abs().sum()) if self.prev_fingers is not None else 0.0
        self.prev_fingers = fingers.clone()

        # 物体轨迹抖动：抓稳之后（对指接触）物体速度的突变
        # 只惩罚「已抓住时物体运动不平滑」，不惩罚正常搬运
        obj_vel = self.entity.get_vel().cpu().numpy()
        jerk = 0.0
        if opposed and self.prev_obj_vel is not None:
            jerk = float(np.linalg.norm(obj_vel - self.prev_obj_vel))
        self.prev_obj_vel = obj_vel.copy()

        # 奖励：稳定成功为主，抬升为辅
        reward = REWARD_LIFT_GAIN * max(0.0, lift - self.prev_lift)
        if opposed:
            reward += REWARD_OPPOSED
        if stable:
            reward += REWARD_STABLE
        reward -= PENALTY_TIME
        if lift < -0.05 and not self.fell:
            reward -= PENALTY_DROP
            self.fell = True
        if self.residual_penalty:
            reward -= PENALTY_RESIDUAL * float(delta.norm()) / math.sqrt(ACTION_DIM)
        if not ok:
            reward -= PENALTY_IK_FAIL

        # 推开惩罚：只在「还没抓住」时生效，避免惩罚正常的搬运位移
        if push > OBJECT_PUSH_TOLERANCE_M and not opposed:
            excess = push - OBJECT_PUSH_TOLERANCE_M
            reward -= min(PENALTY_PUSH_DENSE, PENALTY_PUSH_PER_M * excess)

        # 效率惩罚：手指行程 + 物体轨迹抖动
        # 权重远小于成功奖励(100)，只做「成功后顺手优化」，不会让人为了省能耗而不抓
        self.total_finger_travel += finger_step
        self.total_jerk += jerk
        if self.efficiency_reward:
            reward -= EFF_FINGER_TRAVEL * finger_step
            reward -= EFF_OBJECT_JERK * jerk

        self.prev_lift = max(self.prev_lift, lift)
        self.step_idx += 1

        success = self.hold_run >= HOLD_STEPS
        if success:
            reward += REWARD_SUCCESS
        truncated = self.step_idx >= self.max_steps or bool(env_truncated)
        terminated = success or bool(env_terminated)

        self._frames.append(self._frame())
        info = {"success": success, "lift_m": lift, "contacts": contacts,
                "class_id": self.class_id, "ik_ok": bool(ok),
                "push_m": push, "max_push_m": self.obj_max_push,
                # 效率指标（用于对比 BC-T 与 PPO 的动作精简程度）
                "finger_travel": self.total_finger_travel,
                "obj_jerk": self.total_jerk}
        return self._obs_vector(), reward, terminated, truncated, info

    def render(self):
        return None

    def close(self):
        self.env.close()
