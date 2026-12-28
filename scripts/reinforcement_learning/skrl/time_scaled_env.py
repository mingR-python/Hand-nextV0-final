"""时间缩放环境（HandV1 v4）：PPO 学「每个阶段该走多快」。

═══════════════════════════════════════════════════════════════
为什么这个方向有实测支撑（而空间残差没有）
═══════════════════════════════════════════════════════════════

`probe_energy.py` 测出：动作幅度 ×0.9 → 成功率 67% → 0%。
     动作幅度每一分都必需，没有压缩空间。

`probe_speed.py` 测出：整体时长 ×0.8 → 提速 14%，成功率不变。
     步数里有冗余（闭合/保持阶段腕部静止，那 29 步只是在等物理稳定）。

结论：**这个任务的空间维度已饱和，时间维度还有冗余。**

═══════════════════════════════════════════════════════════════
动作空间设计
═══════════════════════════════════════════════════════════════

不再用 22 维空间残差，改成 **5 维阶段时长倍数**：

    action[i] ∈ [-1, 1]  →  阶段 i 的时长倍数 = 1 + action[i] * MAX_SPEEDUP
    下限 MIN_RATIO 防止阶段被压到 0 步

每个阶段至少保留 3 步（否则动作插值失去意义）。

奖励 = 成功奖励 + 加速奖励 - 失败惩罚
     加速奖励让策略主动压缩冗余阶段，成功奖励保证不牺牲可靠性。

═══════════════════════════════════════════════════════════════
与之前所有尝试的区别
═══════════════════════════════════════════════════════════════

  · 前三次（空间残差）：动作空间够不着失败的量级，且只能加不能减
  · 这次（时间缩放）：动作空间直接作用于已确认有冗余的维度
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
    HOLD_STEPS, grasp_contacts, match_reference, rank_detections,
)
from scripts import train_sorting_act as act
from scripts.sorting_pick_place import CHECKPOINT, load_predictions

# 时间缩放范围
MAX_SPEEDUP = 0.35   # action=+1 时，时长压缩到 0.65 倍（提速 35%）
MAX_SLOWDOWN = 0.35  # action=-1 时，时长延长到 1.35 倍
MIN_PHASE_STEPS = 3  # 任何阶段至少保留的步数

# 奖励
REWARD_SUCCESS = 100.0   # 成功终局（与 v2 一致）
REWARD_SPEED = 40.0      # 提速奖励（满额加速可得）
REWARD_STABLE = 0.10     # 稳定保持每步
PENALTY_TIME = 0.02      # 每步时间惩罚（直接鼓励短回合）
PENALTY_DROP = 5.0       # 物体被碰下桌
PENALTY_PUSH_PER_M = 2.0  # 推开惩罚
OBJECT_PUSH_TOLERANCE_M = 0.040

N_PHASES = len(act.PHASE_STEPS)  # 5
ACTION_DIM = N_PHASES  # 5 维时长倍数


class TimeScaledGraspEnv(gym.Env):
    """单次抓取，PPO 决定每个阶段的时长。"""

    metadata = {"render_modes": []}

    def __init__(self, *, device: str = "cpu", checkpoint=CHECKPOINT,
                 task: str = "sorting_shape_color", frame_stack: int = 4):
        ds.set_device(device)
        self.env = act.make_env(device=device, task=task)
        self.task = task
        self.shape_color = task == "sorting_shape_color"
        self.device = self.env.device
        self.camera = self.env.camera_sys.get_camera(act.CAMERA_NAME)
        self.predictions = load_predictions(checkpoint, self.device)
        self.arm, self.link = act.wrist_model(self.env)
        self.low = torch.as_tensor(self.env.action_space.low, device=self.device)
        self.high = torch.as_tensor(self.env.action_space.high, device=self.device)

        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)
        self.frame_stack = max(1, int(frame_stack))
        self.obs_dim = self._observation_dim()
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), dtype=np.float32)

        self.episode_count = 0
        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self.ik_calls = 0
        self.ik_failures = 0

    def _state_dim(self) -> int:
        state = self.env.observation_space["state"]
        manip, grip, other = state["manipulator"], state["gripper"], state["other"]
        return sum(
            int(np.prod(space.shape))
            for space in (
                manip["qpos"], manip["qvel"], manip["eef_pos"], manip["eef_quat"],
                grip["qpos"], grip["qvel"], grip["tcp_pos"],
                other["sorting_object_pos"], other["sorting_target_pos"],
            )
        )

    def _observation_dim(self) -> int:
        # 每帧：状态 + 类别3 + 阶段5 + 进度1 + 接触4 + (抬升,保持,剩余步数)3
        return (self._state_dim() + 3 + 5 + 1 + 4 + 3) * self.frame_stack

    def _frame(self) -> np.ndarray:
        state = self.env._make_obs(render_cameras=False)["state"] if False else self._last_state
        parts = [
            state["manipulator"]["qpos"], state["manipulator"]["qvel"],
            state["manipulator"]["eef_pos"], state["manipulator"]["eef_quat"],
            state["gripper"]["qpos"], state["gripper"]["qvel"], state["gripper"]["tcp_pos"],
            state["other"]["sorting_object_pos"], state["other"]["sorting_target_pos"],
        ]
        values = [torch.as_tensor(p, dtype=torch.float32).reshape(-1).cpu().numpy() for p in parts]
        base = np.concatenate(values).astype(np.float32)

        class_code = np.zeros(3, dtype=np.float32)
        class_code[self.class_id] = 1.0
        phase = self.phase_at(self.step_idx)
        phase_code = np.zeros(5, dtype=np.float32)
        phase_code[phase] = 1.0
        contacts = self.last_contacts
        contact_code = np.array([1.0 if contacts & (1 << i) else 0.0 for i in range(4)], dtype=np.float32)
        # 剩余步数比例：让策略知道「还能走多久」
        remain = max(0.0, 1.0 - self.step_idx / max(self.total_steps, 1))
        return np.concatenate((
            base, class_code, phase_code,
            np.array([self.phase_progress, contact_code[0], contact_code[1], contact_code[2], contact_code[3],
                      self.prev_lift, min(self.hold_run, HOLD_STEPS) / HOLD_STEPS, remain], dtype=np.float32),
        )).astype(np.float32)

    def _obs_vector(self) -> np.ndarray:
        frames = list(self._frames)
        if not frames:
            frames = [self._frame()]
        while len(frames) < self.frame_stack:
            frames.insert(0, frames[0])
        return np.concatenate(frames).astype(np.float32)

    def phase_at(self, step_idx: int) -> int:
        """当前步属于哪个阶段（基于本次回合的阶段划分）。"""
        cumulative = 0
        for phase, n in enumerate(self.phase_steps):
            cumulative += n
            if step_idx < cumulative:
                return phase
        return N_PHASES - 1

    def phase_progress_at(self, step_idx: int) -> float:
        cumulative = 0
        for phase, n in enumerate(self.phase_steps):
            if step_idx < cumulative + n:
                return (step_idx - cumulative + 1) / max(n, 1)
            cumulative += n
        return 1.0

    def reset(self, *, seed=None, options=None):
        if seed is None and hasattr(self, "_forced_seed"):
            seed = self._forced_seed
            del self._forced_seed

        for attempt in range(20):
            obs, _ = self.env.reset(seed=seed if attempt == 0 else None)
            self._last_state = obs["state"]
            _rgb, (objects, _targets) = act._detect(
                obs, self.camera, shape_color=self.shape_color, table_z=self.env.table_z,
            )
            self.visible_detections = objects
            class_id = self.episode_count % len(act.CLASSES)
            ranked = rank_detections(objects, class_id)
            if not ranked:
                continue
            detection = ranked[0]
            entity = match_reference(self.env, detection)
            if entity is None:
                continue
            break
        else:
            raise RuntimeError("无法找到可见目标物体。")

        self.episode_count += 1
        self.class_id = class_id
        self.detection, self.entity = detection, entity

        state = obs["state"]["manipulator"]
        self.home = state["eef_pos"].flatten().clone()
        self.home_quat = state["eef_quat"].flatten().clone()
        self.quat = self.home_quat
        self.origin = act.visual_origin(self.env, detection.position_m, class_id)
        self.prediction = self.predictions[class_id]
        self.qpos = self.arm.get_qpos().flatten().clone()

        self.step_idx = 0
        self.phase_steps = list(act.PHASE_STEPS)  # 默认时长，step 后按动作更新
        self.total_steps = sum(self.phase_steps)
        self.phase_progress = 0.0
        self.obj_initial_xy = entity.get_pos().cpu().numpy()[:2].copy()
        self.obj_max_push = 0.0
        self.z0 = float(entity.get_pos()[2])
        self.prev_lift = 0.0
        self.hold_run = 0
        self.fell = False
        self.last_contacts = 0

        self._frames.clear()
        self._last_state = obs["state"]
        self.phase_progress = self.phase_progress_at(0)
        self._frames.append(self._frame())
        return self._obs_vector(), {}

    def _apply_time_scale(self, action: np.ndarray) -> None:
        """把 5 维动作转成各阶段步数。"""
        ratios = 1.0 - action * MAX_SPEEDUP  # action=+1 → 0.65 倍时长
        ratios = np.where(action < 0, 1.0 - action * MAX_SLOWDOWN, ratios)
        new_steps = [max(MIN_PHASE_STEPS, int(round(o * r)))
                     for o, r in zip(act.PHASE_STEPS, ratios)]
        self.phase_steps = new_steps
        self.total_steps = sum(new_steps)

    def _base_at(self, step_idx: int) -> tuple[torch.Tensor, torch.Tensor, int, float]:
        """按本次的阶段划分，取该步的 BC-T 腕部/手指基座 + 阶段 + 进度。"""
        cumulative = 0
        for phase, n in enumerate(self.phase_steps):
            if step_idx < cumulative + n:
                progress = (step_idx - cumulative + 1) / max(n, 1)
                # 在该阶段的原始预测序列里线性采样
                orig_start = sum(act.PHASE_STEPS[:phase])
                orig_n = act.PHASE_STEPS[phase]
                pos = min(orig_start + int(round(progress * (orig_n - 1))), len(act.SCHEDULE) - 1)
                row = self.prediction[pos]
                base = act.blend_origin(self.home, self.origin, phase, progress)
                return row[:3] + base, row[3:], phase, progress
            cumulative += n
        # 超出：用最后一步
        row = self.prediction[-1]
        return row[:3] + act.blend_origin(self.home, self.origin, N_PHASES - 1, 1.0), row[3:], N_PHASES - 1, 1.0

    def step(self, action):
        if self.step_idx == 0:
            self._apply_time_scale(np.asarray(action, dtype=np.float32))

        wrist, fingers_base, phase, progress = self._base_at(self.step_idx)
        self.phase_progress = progress

        fingers = torch.clamp(fingers_base, self.low[7:], self.high[7:])
        from scripts.reinforcement_learning.skrl import grasp_fixes as fix
        current = self.arm.get_qpos().flatten()
        qpos, ok = fix.robust_solve(self.arm, self.link, self.quat, current, wrist)
        self.ik_calls += 1
        if not ok or qpos is None:
            self.ik_failures += 1
            qpos = current
        self.qpos = qpos

        full_action = torch.cat((qpos, fingers)).clamp(self.low, self.high)
        obs, _reward, env_terminated, env_truncated, _info = self.env.step(full_action, render_cameras=False)
        self._last_state = obs["state"]

        lift = float(self.entity.get_pos()[2]) - self.z0
        contacts = grasp_contacts(self.env.robot.hand_ent, self.entity)
        self.last_contacts = contacts
        opposed = bool(contacts & 1 and contacts & (2 | 4 | 8))
        stable = lift >= 0.05 and opposed
        self.hold_run = self.hold_run + 1 if stable else 0

        obj_xy = self.entity.get_pos().cpu().numpy()[:2]
        push = float(np.linalg.norm(obj_xy - self.obj_initial_xy))
        self.obj_max_push = max(self.obj_max_push, push)

        reward = 0.0
        if opposed:
            reward += 0.02
        if stable:
            reward += REWARD_STABLE
        reward -= PENALTY_TIME
        if lift < -0.05 and not self.fell:
            reward -= PENALTY_DROP
            self.fell = True
        if push > OBJECT_PUSH_TOLERANCE_M and not opposed:
            reward -= min(0.2, PENALTY_PUSH_PER_M * (push - OBJECT_PUSH_TOLERANCE_M))

        self.prev_lift = max(self.prev_lift, lift)
        self.step_idx += 1

        success = self.hold_run >= HOLD_STEPS
        truncated = self.step_idx >= self.total_steps or bool(env_truncated)
        terminated = success or bool(env_terminated)

        if success:
            # 加速奖励：实际步数相对原始 125 步的压缩比例
            speedup = max(0.0, 1.0 - sum(self.phase_steps) / len(act.SCHEDULE))
            reward += REWARD_SUCCESS + REWARD_SPEED * (speedup / MAX_SPEEDUP)

        self._frames.append(self._frame())
        info = {"success": success, "lift_m": lift, "contacts": contacts,
                "class_id": self.class_id, "ik_ok": bool(ok),
                "push_m": push, "max_push_m": self.obj_max_push,
                "total_steps": sum(self.phase_steps),
                "speedup": max(0.0, 1.0 - sum(self.phase_steps) / len(act.SCHEDULE))}
        return self._obs_vector(), reward, terminated, truncated, info

    def render(self):
        return None

    def close(self):
        self.env.close()
