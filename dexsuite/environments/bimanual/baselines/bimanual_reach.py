"""Bimanual reach baseline environment.

Each arm must move its tool center point to an independent sampled target
marker.
"""
# 模块文档字符串：双臂触达基线环境，每只手臂须把工具中心点移到独立采样的目标标记处

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from typing import Any  # 任意类型占位符

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库
from torch import Tensor  # Tensor 类型别名，用于类型标注

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境基类
from dexsuite.utils.randomizers import (  # 随机采样工具
    sample_in_aabb_center_xyz_band,  # 在包围盒中心 xyz 带内采样三维位置
)

# Simulation
# 仿真参数区
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 每个时间步的子步数
HORIZON = 200  # 回合最大步数（截断长度）

# Task
# 任务参数区
TARGET_RADIUS = 0.03  # 目标球半径（米）
SPAWN_MARGIN = 0.02  # 采样区域边距（米）

# Reward shaping (kept for tuning; not all are used directly)
# 奖励塑形参数（保留用于调参；并非全部直接使用）
POS_TRACK_W = -0.20  # 末端位置跟踪奖励权重
POS_FINE_W = +0.10  # 末端精细位置跟踪奖励权重
FINE_THRESH = 0.05  # 精细项触发阈值（米）：距离小于 5 厘米时触发

ACT_RATE_W = -1.0e-3  # 动作变化平方惩罚权重
JOINT_VEL_W = -1.0e-3  # 关节速度平方惩罚权重

# Success
# 成功判定区
SUCCESS_THRESHOLD = 0.03  # 成功判定距离阈值（米）


@register_env("bimanual_reach")  # 以名字 "bimanual_reach" 注册本环境
class BimanualReachEnv(BaseEnv):  # 双臂触达环境类，继承 BaseEnv
    """A bimanual-arm environment for reaching a static floating target sphere."""
    # 类文档字符串：用于触达静态悬浮目标球的双臂环境

    def __init__(  # 构造函数
        self,
        *,
        robot,  # 机器人配置
        cameras,  # 相机配置
        sim,  # 仿真配置
        render_mode: str | None = None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kwargs,  # 透传场景关键字参数
    ):
        super().__init__(  # 调用基类构造函数
            robot_options=robot,  # 传入机器人配置
            cameras_options=cameras,  # 传入相机配置
            sim_options=sim,  # 传入仿真配置
            render_mode=render_mode,  # 传入渲染模式
            seed=seed,  # 传入随机种子
            sim_dt=SIM_DT,  # 传入仿真时间步长
            substeps=SUBSTEPS,  # 传入子步数
            horizon=HORIZON,  # 传入回合长度
            **scene_kwargs,  # 透传场景参数
        )

    def _setup_scene(self) -> None:  # 场景搭建钩子
        """Adds left/right target spheres to the simulation scene."""
        # 方法文档字符串：向仿真场景添加左右目标球
        # Call base to set up robot, ground plane, etc.
        # 调用基类设置机器人、地面等
        self.target_sphere_left = self.scene.add_entity(  # 添加左侧目标球实体
            gs.morphs.Sphere(  # 球体几何
                radius=TARGET_RADIUS,  # 半径为目标半径
                fixed=True,  # 固定不动
                collision=False,  # 无碰撞
            ),
            surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0)),  # 亮红色表面
        )
        self.target_sphere_right = self.scene.add_entity(  # 添加右侧目标球实体
            gs.morphs.Sphere(  # 球体几何
                radius=TARGET_RADIUS,  # 半径为目标半径
                fixed=True,  # 固定不动
                collision=False,  # 无碰撞
            ),
            surface=gs.surfaces.Default(color=(0.0, 1.0, 0.0)),  # 亮绿色表面
        )

    def _on_episode_start(self, envs_idx: Tensor | None) -> None:  # 回合开始钩子：重新采样目标位置
        """Resamples left/right target positions at the start of each episode.

        Args:
            envs_idx: A tensor of environment indices to reset. If None,
                all environments are reset.
        """
        # 方法文档字符串：每回合开始时重新采样左右目标位置；envs_idx 为要复位的环境索引张量，None 表示全部复位
        # Sample new positions within bounded boxes on each half of the workspace
        # 在工作空间每半区的有界盒内采样新位置
        target_position_left = sample_in_aabb_center_xyz_band(  # 在 y 高半区采样左侧目标位置
            self.world_aabb.half("y", "high").with_margin(  # 取 y 高半区并内缩边距
                SPAWN_MARGIN,  # 内缩 SPAWN_MARGIN
            ),
            band_xyz=(0.17, 0.27, 0.15),  # xyz 采样带半径
            mode="ellipsoid",  # 椭球采样模式（三维更均匀）
            env_idx=envs_idx,  # 环境索引
        )
        self.target_sphere_left.set_pos(target_position_left, envs_idx=envs_idx)  # 设置左侧目标球位置

        target_position_right = sample_in_aabb_center_xyz_band(  # 在 y 低半区采样右侧目标位置
            self.world_aabb.half("y", "low").with_margin(  # 取 y 低半区并内缩边距
                SPAWN_MARGIN,  # 内缩 SPAWN_MARGIN
            ),
            band_xyz=(0.17, 0.27, 0.15),  # xyz 采样带半径
            mode="ellipsoid",  # 椭球采样模式
            env_idx=envs_idx,  # 环境索引
        )
        self.target_sphere_right.set_pos(target_position_right, envs_idx=envs_idx)  # 设置右侧目标球位置

    def _get_extra_obs(self) -> dict[str, Any]:  # 额外观测钩子
        """Appends the target's position to the observation dictionary.

        Returns:
            A dictionary containing the target's 3D position.
        """
        # 方法文档字符串：将目标位置追加到观测字典，返回含目标三维位置的字典
        return {  # 返回额外观测字典
            "target_left_pos": self.target_sphere_left.get_pos(),  # 左侧目标球位置
            "target_left_quat": self.target_sphere_left.get_quat(),  # 左侧目标球姿态四元数
            "target_right_pos": self.target_sphere_right.get_pos(),  # 右侧目标球位置
            "target_right_quat": self.target_sphere_right.get_quat(),  # 右侧目标球姿态四元数
        }

    # 以下是已注释掉的奖励计算函数（保留备用，未启用）
    # def _compute_reward(self, obs: dict[str, Any]) -> Tensor:
    #     """Compute the reward for the reach task.

    #     The reward consists of:
    #     - Position tracking: Penalty based on distance to target
    #     - Fine-grained positioning: Bonus when close to target
    #     - Joint velocity penalty: Encourages smooth motion
    #     - Success bonus: One-time reward for reaching target

    #     Args:
    #         obs: The current observation dictionary.

    #     Returns:
    #         A tensor of shape (B,) containing the reward for each environment.
    #     """
    #     # Extract relevant observations
    #     tcp_position = obs["state"]["gripper"]["tcp_pos"]
    #     target_position = obs["state"]["other"]["target_pos"]
    #     qvel = obs["state"]["manipulator"]["qvel"]
    #     last_action = obs["state"]["other"]["last_action"]
    #     action = obs["state"]["other"]["action"]
    #     # Distance to target
    #     distance = torch.linalg.norm(tcp_position - target_position, dim=-1)  # (B,)

    #     # Position tracking reward (negative distance penalty)
    #     r_pos = POS_TRACK_W * distance

    #     # Fine-grained positioning reward (bonus when very close)
    #     proximity = torch.clamp(
    #         (FINE_THRESH - distance) / FINE_THRESH, min=0.0, max=1.0
    #     )
    #     r_fine = POS_FINE_W * (proximity * proximity)

    #     # Joint velocity penalty (encourages smooth motion)
    #     r_jvel = JOINT_VEL_W * torch.sum(qvel * qvel, dim=-1)

    #     # Action rate penalty (encourages smooth actions)
    #     r_arate = ACT_RATE_W * torch.sum((action - last_action) ** 2, dim=-1)

    #     # Success bonus (one-time reward for reaching target)
    #     success = distance < SUCCESS_THRESHOLD
    #     r_success = success.to(distance.dtype) * SUCCESS_BONUS

    #     # Total reward
    #     reward = r_pos + r_fine + r_jvel + r_success + r_arate

    #     return reward

    def _is_success(self, obs: dict[str, Any]) -> Tensor:  # 成功判定钩子
        """Checks if the task is successful.

        Args:
            obs: The current observation dictionary.

        Returns:
            A boolean tensor of shape (B,) indicating success for each env.
        """
        # 方法文档字符串：判断任务是否成功，返回形状 (B,) 的布尔张量，指示每个环境是否成功
        tcp_pos_left = obs["state"]["left"]["gripper"]["tcp_pos"]  # 左臂夹爪 TCP 位置
        tcp_pos_right = obs["state"]["right"]["gripper"]["tcp_pos"]  # 右臂夹爪 TCP 位置
        target_pos_left = obs["state"]["other"]["target_left_pos"]  # 左侧目标位置
        target_pos_right = obs["state"]["other"]["target_right_pos"]  # 右侧目标位置

        distance_left = torch.norm(tcp_pos_left - target_pos_left, dim=-1)  # 左臂 TCP 到目标距离 (B,)
        distance_right = torch.norm(tcp_pos_right - target_pos_right, dim=-1)  # 右臂 TCP 到目标距离 (B,)
        is_left_within_success_threshold = distance_left < SUCCESS_THRESHOLD  # 左臂是否在成功阈值内
        is_right_within_success_threshold = distance_right < SUCCESS_THRESHOLD  # 右臂是否在成功阈值内
        return torch.bitwise_and(  # 返回左右臂同时达标的逻辑与
            is_left_within_success_threshold,  # 左臂达标标志
            is_right_within_success_threshold,  # 右臂达标标志
        )

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定钩子
        return self._is_tcp_outside_workspace(obs)  # 直接以 TCP 是否出界作为失败判定
