"""Single-arm reach baseline environment.

The robot must move its tool center point to a sampled 3D target marker.
"""
# 模块文档字符串：单臂到达基线环境，机器人需将工具中心点移动到采样的三维目标标记处

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from typing import Any  # 任意类型占位符

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器，将环境登记到全局注册表
from dexsuite.environments.base_env import BaseEnv  # 基础环境基类
from dexsuite.utils.randomizers import (  # 随机化采样工具
    sample_in_aabb_center_xyz_band,  # 在 AABB 中心 xyz 带内采样三维位置
)

# Simulation
# 仿真参数配置
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 物理子步数
HORIZON = 100  # At 20hz this is 5 seconds（回合最大步数，20Hz 下为 5 秒）

# Task
# 任务相关常量
TARGET_RADIUS = 0.03  # 目标球半径（米）
SPAWN_MARGIN = 0.05  # 采样区域收缩边距（米）

# Reward shaping
# 奖励塑形参数
POS_TRACK_W = -0.20  # end_effector_position_tracking（末端位置追踪项权重，负值表示距离惩罚）
POS_FINE_W = +0.10  # end_effector_position_tracking_fine_grained（细粒度末端追踪项权重）
FINE_THRESH = 0.05  # meters: when the fine-grained term "hits" (ON if d < 5 cm)（细粒度项触发阈值，距离小于 5 厘米时生效）

ACT_RATE_W = -1.0e-3  # action_rate penalty on squared action change（动作变化率惩罚权重）
JOINT_VEL_W = -1.0e-3  # joint_vel penalty on squared joint velocity（关节速度惩罚权重）

# Success
# 成功判定参数
SUCCESS_THRESHOLD = 0.05  # 3 cm success, like your docstring（成功距离阈值，3 厘米）
SUCCESS_BONUS = 10.0  # one-time on success (optional)（成功一次性奖励，可选）


@register_env("reach")  # 将该环境以名字 "reach" 注册到全局环境注册表
class ReachEnv(BaseEnv):  # 单臂到达环境类，继承 BaseEnv
    """A single-arm environment for reaching a static floating target sphere."""  # 类文档字符串：到达一个静止悬浮目标球的单臂环境

    def __init__(  # 构造函数
        self,
        *,
        robot,  # 机器人配置
        cameras,  # 相机配置
        sim,  # 仿真配置
        render_mode: str | None = None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kwargs,  # 透传给底层 genesis.Scene 的额外关键字参数
    ):
        """Initialize the environment.

        Args:
            robot: Robot options.
            cameras: Camera options.
            sim: Simulation options.
            render_mode: Rendering mode. Use "human" to open the viewer.
            seed: Optional random seed.
            scene_kwargs: Additional keyword arguments forwarded to the underlying genesis.Scene.
        """
        # 方法文档字符串：初始化环境；各参数含义见 Args 说明
        super().__init__(  # 调用父类 BaseEnv 构造函数
            robot_options=robot,  # 传入机器人配置
            cameras_options=cameras,  # 传入相机配置
            sim_options=sim,  # 传入仿真配置
            render_mode=render_mode,  # 传入渲染模式
            seed=seed,  # 传入随机种子
            sim_dt=SIM_DT,  # 传入仿真时间步长
            substeps=SUBSTEPS,  # 传入子步数
            horizon=HORIZON,  # 传入回合最大步数
            **scene_kwargs,  # 透传额外场景参数
        )

    def _setup_scene(self) -> None:  # 场景搭建钩子：创建目标球实体
        """Create the target sphere entity."""  # 方法文档字符串：创建目标球实体
        self.target_sphere = self.scene.add_entity(  # 添加目标球实体并保存引用
            gs.morphs.Sphere(  # 球体几何
                radius=TARGET_RADIUS,  # 半径 TARGET_RADIUS
                fixed=True,  # 固定（不参与动力学）
                collision=False,  # 无碰撞
            ),
            surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0)),  # Bright red（表面颜色：亮红色）
        )

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子：重新采样目标位置
        """Resample the target position at the start of each episode.

        Args:
            envs_idx: A tensor of environment indices to reset. If None,
                all environments are reset.
        """
        # 方法文档字符串：每回合开始时重新采样目标位置；envs_idx 为待复位环境索引，None 表示全部
        # Sample a new 3D position within a bounded box around the workspace center
        # 在工作空间中心周围的有界盒内采样新的三维位置
        target_position = sample_in_aabb_center_xyz_band(  # 在 AABB 中心 xyz 带内采样目标位置
            self.world_aabb.with_margin(SPAWN_MARGIN),  # shrink box first（先将包围盒内缩 SPAWN_MARGIN）
            band_xyz=(0.15, 0.20, 0.10),  # xyz 三轴采样带
            mode="ellipsoid",  # optional: uniform volume is nicer in 3D（椭球采样模式，三维下体积分布更均匀）
            env_idx=envs_idx,  # 指定要采样的环境子集
        )
        self.target_sphere.set_pos(target_position, envs_idx=envs_idx)  # 设置目标球位置

    def _get_extra_obs(self) -> dict[str, Any]:  # 提供额外观测
        """Expose the target pose in obs['state']['other'].

        Returns:
            A dictionary containing the target pose tensors.
        """
        # 方法文档字符串：将目标位姿暴露到 obs['state']['other']，返回含目标位姿张量的字典
        return {  # 返回额外观测字典
            "target_pos": self.target_sphere.get_pos(),  # 目标球位置
            "target_quat": self.target_sphere.get_quat(),  # 目标球姿态四元数
        }

    def _compute_reward(self, obs: dict[str, Any]) -> torch.Tensor:  # 计算到达任务奖励
        """Compute the reward for the reach task.

        The reward consists of:
        - Position tracking: Penalty based on distance to target
        - Fine-grained positioning: Bonus when close to target
        - Joint velocity penalty: Encourages smooth motion
        - Success bonus: One-time reward for reaching target

        Args:
            obs: The current observation dictionary.

        Returns:
            A tensor of shape (B,) containing the reward for each environment.
        """
        # 方法文档字符串：计算到达任务奖励，由位置追踪、细粒度定位、关节速度惩罚、成功奖励构成，返回形状 (B,)
        # Extract relevant observations
        # 提取相关观测量
        tcp_position = obs["state"]["gripper"]["tcp_pos"]  # 工具中心点位置
        target_position = obs["state"]["other"]["target_pos"]  # 目标位置
        qvel = obs["state"]["manipulator"]["qvel"]  # 关节速度
        last_action = obs["state"]["other"]["last_action"]  # 上一动作
        action = obs["state"]["other"]["action"]  # 当前动作
        # Distance to target
        # 计算到目标的距离
        tcp_to_target_distance = torch.linalg.norm(  # TCP 到目标的欧氏距离
            tcp_position - target_position,  # 位置差
            dim=-1,  # 沿最后一维求范数
        )  # (B,)（形状 (B,)）

        # Position tracking reward (negative distance penalty)
        # 位置追踪奖励（距离负惩罚）
        r_pos = POS_TRACK_W * tcp_to_target_distance  # 位置追踪奖励 = 权重 * 距离

        # Fine-grained positioning reward (bonus when very close)
        # 细粒度定位奖励（非常接近时给奖励）
        proximity = torch.clamp(  # 接近程度 = 截断到 [0,1] 的归一化接近量
            (FINE_THRESH - tcp_to_target_distance) / FINE_THRESH,  # 距离小于阈值时为正
            min=0.0,  # 下限 0
            max=1.0,  # 上限 1
        )
        r_fine = POS_FINE_W * (proximity * proximity)  # 细粒度奖励 = 权重 * 接近程度的平方

        # Joint velocity penalty (encourages smooth motion)
        # 关节速度惩罚（鼓励平滑运动）
        r_jvel = JOINT_VEL_W * torch.sum(qvel * qvel, dim=-1)  # 关节速度平方和乘以权重

        # Action rate penalty (encourages smooth actions)
        # 动作变化率惩罚（鼓励平滑动作）
        r_arate = ACT_RATE_W * torch.sum((action - last_action) ** 2, dim=-1)  # 相邻动作差平方和乘以权重

        # Success bonus (one-time reward for reaching target)
        # 成功奖励（到达目标的一次性奖励）
        is_success = tcp_to_target_distance < SUCCESS_THRESHOLD  # 距离小于阈值判定为成功
        r_success = is_success.to(tcp_to_target_distance.dtype) * SUCCESS_BONUS  # 布尔转数值后乘以成功奖励

        # Total reward
        # 总奖励
        reward = r_pos + r_fine + r_jvel + r_success + r_arate  # 各分项求和

        return reward  # 返回总奖励

    def _is_success(self, obs: dict[str, Any]) -> torch.Tensor:  # 成功判定
        """Checks if the task is successful.

        Args:
            obs: The current observation dictionary.

        Returns:
            A boolean tensor of shape (B,) indicating success for each env.
        """
        # 方法文档字符串：判断任务是否成功，返回形状 (B,) 的布尔张量
        tcp_position = obs["state"]["gripper"]["tcp_pos"]  # 工具中心点位置
        target_position = obs["state"]["other"]["target_pos"]  # 目标位置

        tcp_to_target_distance = torch.norm(tcp_position - target_position, dim=-1)  # (B,)（TCP 到目标距离 (B,)）
        is_within_success_threshold = tcp_to_target_distance < SUCCESS_THRESHOLD  # 距离是否小于成功阈值
        return is_within_success_threshold  # 返回成功标志

    # def _is_failure(self, obs) -> torch.Tensor:
    #     return self._is_tcp_outside_workspace(obs)
