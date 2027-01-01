"""BC-T 残差抓取环境：保留 BC-T 轨迹，RL 只学习小幅动作修正。"""

from __future__ import annotations

import math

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
from scripts.sorting_pick_place import CHECKPOINT, load_predictions

OBS_DIM = 92 + 3 + 5 + 1 + 4 + 2  # 状态92 + 类别3 + 阶段5 + 进度1 + 接触4 + 抬升/保持2
WRIST_RESIDUAL_M = 0.02  # 腕部残差最大 2 cm（放宽以修复抓空/碰掉）
ORIENT_RESIDUAL_RAD = 0.10  # 腕部姿态残差最大 0.1 弧度
FINGER_RESIDUAL_RAD = 0.20  # 手指残差最大 0.2 弧度
ACTION_DIM = 3 + 3 + 16  # 位置 3 + 姿态 3 + 手指 16


def rotvec_quat(rotvec: torch.Tensor) -> torch.Tensor:
    """把旋转向量（wxyz 顺序四元数）转为四元数。"""
    angle = torch.linalg.norm(rotvec)  # 旋转角
    if float(angle) < 1e-6:  # 接近零旋转
        return torch.tensor((1.0, 0.0, 0.0, 0.0), dtype=rotvec.dtype, device=rotvec.device)
    axis = rotvec / angle  # 旋转轴
    half = angle / 2.0  # 半角
    return torch.cat((torch.cos(half).reshape(1), torch.sin(half) * axis))  # (w, x, y, z)


def flat_state(obs: dict) -> np.ndarray:
    """把环境状态压成 92 维向量（与分拣 RL 包装器一致）。"""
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

    def __init__(self, *, device: str = "cpu", checkpoint=CHECKPOINT, task: str = "sorting_shape_color"):
        ds.set_device(device)  # 设置设备
        self.env = act.make_env(device=device, task=task)  # 原始分拣环境
        self.device = self.env.device  # 计算设备
        self.camera = self.env.camera_sys.get_camera(act.CAMERA_NAME)  # 俯视相机
        self.predictions = load_predictions(checkpoint, self.device)  # BC-T 各类别轨迹
        self.arm, self.link = act.wrist_model(self.env)  # 逆运动学模型
        self.low = torch.as_tensor(self.env.action_space.low, device=self.device)  # 动作下界
        self.high = torch.as_tensor(self.env.action_space.high, device=self.device)  # 动作上界
        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)  # 22 维残差
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), dtype=np.float32)  # 观测
        self.episode_count = 0  # 回合计数（循环选类别/颜色）
        self.max_steps = len(act.SCHEDULE)  # 一次尝试的步数

    def _obs_vector(self) -> np.ndarray:
        base = flat_state(self._last_obs)  # 92 维状态
        class_code = np.zeros(3, dtype=np.float32)  # 类别独热
        class_code[self.class_id] = 1.0
        phase, progress = act.SCHEDULE[min(self.step_idx, self.max_steps - 1)]  # 当前阶段与进度
        phase_code = np.zeros(5, dtype=np.float32)  # 阶段独热
        phase_code[phase] = 1.0
        contacts = self.last_contacts  # 当前接触位掩码
        contact_code = np.array([1.0 if contacts & (1 << i) else 0.0 for i in range(4)], dtype=np.float32)  # 四指接触
        return np.concatenate((
            base, class_code, phase_code, np.array([progress], dtype=np.float32),  # 基础观测
            contact_code,  # 接触位
            np.array([self.prev_lift, min(self.hold_run, HOLD_STEPS) / HOLD_STEPS], dtype=np.float32),  # 抬升与保持
        )).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is None and hasattr(self, "_forced_seed"):  # 支持包装器无法传 seed 的评估场景
            seed = self._forced_seed  # 取预设种子
            del self._forced_seed  # 用后清除
        for attempt in range(20):  # 最多重采样 20 次布局
            obs, _ = self.env.reset(seed=seed if attempt == 0 else None)  # 重置
            self._last_obs = obs  # 保存观测
            _rgb, (objects, _targets) = act._detect(  # 检测物体
                obs, self.camera, shape_color=True, table_z=self.env.table_z,  # 使用高度过滤
            )
            class_id = self.episode_count % len(act.CLASSES)  # 轮换形状
            ranked = rank_detections(objects, class_id)  # 候选物体（按形状）
            if not ranked:
                continue  # 不可见则重采样
            detection = ranked[0]  # 选第一个
            entity = match_reference(self.env, detection)  # 关联实体
            if entity is None:
                continue  # 关联失败则重采样
            break
        else:
            raise RuntimeError("残差环境无法找到可见目标物体。")

        self.episode_count += 1  # 回合计数
        self.class_id = class_id  # 记录目标属性
        self.detection, self.entity = detection, entity  # 记录检测与实体
        state = obs["state"]["manipulator"]  # 机器人状态
        self.home = state["eef_pos"].flatten().clone()  # 初始末端位置
        self.home_quat = state["eef_quat"].flatten().clone()  # 初始末端姿态
        self.quat = self.home_quat  # 跟踪姿态
        self.origin = act.visual_origin(self.env, detection.position_m, class_id)  # 接近原点
        prediction = self.predictions[class_id]  # 该类别的 19 维动作序列
        self.base_wrist, self.base_fingers = [], []  # BC-T 基座动作
        for (phase, progress), row in zip(act.SCHEDULE, prediction, strict=True):  # 逐阶段
            self.base_wrist.append(row[:3] + act.blend_origin(self.home, self.origin, phase, progress))  # 腕部基座
            self.base_fingers.append(row[3:])  # 手指基座
        self.qpos = self.arm.get_qpos().flatten().clone()  # 当前关节角
        self.step_idx = 0  # 步索引
        self.z0 = float(entity.get_pos()[2])  # 初始高度
        self.prev_lift = 0.0  # 上一抬升
        self.hold_run = 0  # 稳定保持计数
        self.fell = False  # 是否已经判定碰下桌
        self.last_contacts = 0  # 当前接触位掩码
        return self._obs_vector(), {}

    def step(self, action):
        delta = torch.as_tensor(action, dtype=torch.float32, device=self.device).reshape(-1).clamp(-1, 1)  # 残差
        index = min(self.step_idx, self.max_steps - 1)  # 当前步
        wrist = self.base_wrist[index] + delta[:3] * WRIST_RESIDUAL_M  # 腕部位置 = BC-T + 残差
        orientation = quat_mul_wxyz_torch(  # 腕部姿态 = 残差旋转 ⊗ BC-T 姿态
            rotvec_quat(delta[3:6] * ORIENT_RESIDUAL_RAD), self.quat,  # 小角度旋转叠加
        )
        fingers = torch.clamp(  # 手指 = BC-T + 残差
            self.base_fingers[index] + delta[6:] * FINGER_RESIDUAL_RAD,  # 合成
            self.low[7:], self.high[7:],  # 裁剪到手部动作界
        )
        qpos = act.solve(self.arm, self.link, orientation, self.arm.get_qpos().flatten(), wrist)  # IK
        if qpos is None:  # IK 失败则保持上一关节
            qpos = self.qpos
        self.qpos = qpos  # 更新
        full_action = torch.cat((qpos, fingers)).clamp(self.low, self.high)  # 完整动作
        obs, _reward, env_terminated, env_truncated, _info = self.env.step(full_action, render_cameras=False)  # 物理步
        self._last_obs = obs  # 更新观测

        lift = float(self.entity.get_pos()[2]) - self.z0  # 抬升高度
        contacts = grasp_contacts(self.env.robot.hand_ent, self.entity)  # 接触位
        self.last_contacts = contacts  # 保存接触位供观测使用
        opposed = bool(contacts & 1 and contacts & (2 | 4 | 8))  # 拇指与对向指接触
        self.hold_run = self.hold_run + 1 if lift >= 0.05 and opposed else 0  # 稳定保持计数
        reward = 5.0 * max(0.0, lift - self.prev_lift) + (0.02 if opposed else 0.0) - 0.01  # 基础奖励
        if lift < -0.05 and not self.fell:  # 物体被碰下桌
            reward -= 5.0  # 重惩罚
            self.fell = True  # 只罚一次
        self.prev_lift = max(self.prev_lift, lift)  # 更新最大抬升
        self.step_idx += 1  # 步进

        success = self.hold_run >= HOLD_STEPS  # 抓取成功
        if success:  # 成功奖励
            reward += 10.0  # 成功终局奖励
        truncated = self.step_idx >= self.max_steps or bool(env_truncated)  # 轨迹结束
        terminated = success or bool(env_terminated)  # 成功或环境终止
        info = {"success": success, "lift_m": lift, "contacts": contacts,
                "class_id": self.class_id}  # 信息
        return self._obs_vector(), reward, terminated, truncated, info

    def render(self):
        return None

    def close(self):
        self.env.close()
