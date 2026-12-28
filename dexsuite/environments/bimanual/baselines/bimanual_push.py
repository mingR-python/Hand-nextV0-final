"""Bimanual push baseline environment.

Each arm must push its own cube across the table into a nearby goal region.
"""
# 模块文档字符串：双臂推物基线环境，每只手臂须把各自的立方体沿桌面推到附近目标区域

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境基类
from dexsuite.utils.randomizers import sample_in_aabb_center_xy_band  # 在包围盒中心 xy 带内采样位置
from dexsuite.utils.workspace_utils import outside_aabb  # 判断点是否在 AABB 包围盒外

# Simulation
# 仿真参数区
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 每个时间步的子步数
HORIZON = 200  # 回合最大步数（截断长度）

# Task
# 任务参数区
CUBE_SIZE = 0.05  # 立方体边长（米）
GOAL_R = 0.02  # 目标标记球半径（米）

# Sampling
# 采样参数区
BAND_XY = 0.10  # 采样带半径（米）
GOAL_Y_OFFSET = -0.20  # 目标相对立方体的 y 向偏移（米）

# Success / failure
# 成功/失败判定区
SUCCESS_THR = 0.03  # 成功判定距离阈值（米）
LIFT_THR = 0.03  # 判定立方体被抬起的 z 向阈值（米）


@register_env("bimanual_push")  # 以名字 "bimanual_push" 注册本环境
class BimanualPushEnv(BaseEnv):  # 双臂推物环境类，继承 BaseEnv
    """Push two cubes to their respective goal markers."""
    # 类文档字符串：将两个立方体推到各自目标标记

    def __init__(  # 构造函数
        self,
        *,
        robot=None,  # 机器人配置
        cameras=None,  # 相机配置
        sim=None,  # 仿真配置
        render_mode: str | None = None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kw,  # 透传场景关键字参数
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
            **scene_kw,  # 透传场景参数
        )

    def _setup_scene(self) -> None:  # 场景搭建钩子：添加立方体与目标标记
        self.left_cube = self.scene.add_entity(  # 添加左侧立方体实体
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 盒体几何
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self.goal_left = self.scene.add_entity(  # 添加左侧目标标记实体
            gs.morphs.Sphere(radius=GOAL_R, fixed=True, collision=False),  # 固定无碰撞小球
            surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0)),  # 红色表面
        )
        self.right_cube = self.scene.add_entity(  # 添加右侧立方体实体
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 盒体几何
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self.goal_right = self.scene.add_entity(  # 添加右侧目标标记实体
            gs.morphs.Sphere(radius=GOAL_R, fixed=True, collision=False),  # 固定无碰撞小球
            surface=gs.surfaces.Default(color=(0.0, 1.0, 0.0)),  # 绿色表面
        )

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子：重新采样初始位置
        cube_pos_left = sample_in_aabb_center_xy_band(  # 在高 y 半区采样左侧立方体位置
            self.world_aabb.half(axis="y", side="high"),  # y 高半区
            band_xy=BAND_XY,  # 采样带半径
            z=CUBE_SIZE * 0.5,  # 中心高度为半边长
            env_idx=envs_idx,  # 环境索引
        )
        self.left_cube.set_pos(cube_pos_left, envs_idx=envs_idx)  # 设置左侧立方体位置
        # left goal: shift cube along -Y, clamp to workspace
        # 左侧目标：沿 -Y 平移立方体位置并夹取到工作空间内
        self.goal_left.set_pos(  # 设置左侧目标位置
            self.world_aabb.clamp(  # 将结果夹取到工作空间包围盒内
                cube_pos_left  # 立方体位置
                + torch.tensor([0.0, GOAL_Y_OFFSET, 0.0], device=self.device),  # 加上 y 向偏移
            ),
            envs_idx=envs_idx,  # 环境索引
        )

        cube_pos_right = sample_in_aabb_center_xy_band(  # 在低 y 半区采样右侧立方体位置
            self.world_aabb.half(axis="y", side="low"),  # y 低半区
            band_xy=BAND_XY,  # 采样带半径
            z=CUBE_SIZE * 0.5,  # 中心高度为半边长
            env_idx=envs_idx,  # 环境索引
        )
        self.right_cube.set_pos(cube_pos_right, envs_idx=envs_idx)  # 设置右侧立方体位置
        # right goal: shift cube along +Y, clamp to workspace
        # 右侧目标：沿 +Y 平移立方体位置并夹取到工作空间内
        self.goal_right.set_pos(  # 设置右侧目标位置
            self.world_aabb.clamp(  # 将结果夹取到工作空间包围盒内
                cube_pos_right  # 立方体位置
                + torch.tensor([0.0, -GOAL_Y_OFFSET, 0.0], device=self.device),  # 加上反号 y 向偏移
            ),
            envs_idx=envs_idx,  # 环境索引
        )

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测钩子
        return {  # 返回额外观测字典
            "left_cube_pos": self.left_cube.get_pos(),  # 左侧立方体位置
            "left_cube_quat": self.left_cube.get_quat(),  # 左侧立方体姿态四元数
            "goal_left_pos": self.goal_left.get_pos(),  # 左侧目标位置
            "right_cube_pos": self.right_cube.get_pos(),  # 右侧立方体位置
            "right_cube_quat": self.right_cube.get_quat(),  # 右侧立方体姿态四元数
            "goal_right_pos": self.goal_right.get_pos(),  # 右侧目标位置
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        left_cube_position = obs["state"]["other"]["left_cube_pos"].reshape(-1, 3)  # 左侧立方体位置 (B,3)
        goal_left_position = obs["state"]["other"]["goal_left_pos"].reshape(-1, 3)  # 左侧目标位置 (B,3)
        left_distance_to_goal = torch.norm(  # 左侧立方体到目标距离
            left_cube_position - goal_left_position,  # 位置差
            dim=-1,  # 沿最后一维求范数
        )

        right_cube_position = obs["state"]["other"]["right_cube_pos"].reshape(-1, 3)  # 右侧立方体位置 (B,3)
        goal_right_position = obs["state"]["other"]["goal_right_pos"].reshape(-1, 3)  # 右侧目标位置 (B,3)
        right_distance_to_goal = torch.norm(  # 右侧立方体到目标距离
            right_cube_position - goal_right_position,  # 位置差
            dim=-1,  # 沿最后一维求范数
        )

        return (left_distance_to_goal < SUCCESS_THR) & (right_distance_to_goal < SUCCESS_THR)  # 两侧都小于阈值即成功

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定钩子
        is_tcp_outside_workspace = self._is_tcp_outside_workspace(obs)  # TCP 是否出界

        left_cube_position = obs["state"]["other"]["left_cube_pos"].reshape(-1, 3)  # 左侧立方体位置 (B,3)
        left_cube_z = left_cube_position[:, 2]  # 左侧立方体 z 坐标
        is_left_cube_lifted = left_cube_z > (CUBE_SIZE * 0.5 + LIFT_THR)  # 左侧立方体是否被抬起（超出贴桌高度）

        right_cube_position = obs["state"]["other"]["right_cube_pos"].reshape(-1, 3)  # 右侧立方体位置 (B,3)
        right_cube_z = right_cube_position[:, 2]  # 右侧立方体 z 坐标
        is_right_cube_lifted = right_cube_z > (CUBE_SIZE * 0.5 + LIFT_THR)  # 右侧立方体是否被抬起

        # Failure if any cube is outside the workspace AABB
        # 若任一方块越出工作空间 AABB 即失败

        is_left_cube_outside_aabb = outside_aabb(  # 左侧立方体是否出界
            left_cube_position,  # 左侧位置
            self.world_aabb.min,  # 包围盒下界
            self.world_aabb.max,  # 包围盒上界
        )
        is_right_cube_outside_aabb = outside_aabb(  # 右侧立方体是否出界
            right_cube_position,  # 右侧位置
            self.world_aabb.min,  # 包围盒下界
            self.world_aabb.max,  # 包围盒上界
        )

        return (  # 返回是否失败
            is_tcp_outside_workspace  # TCP 出界
            | is_left_cube_lifted  # 或左侧立方体被抬起
            | is_right_cube_lifted  # 或右侧立方体被抬起
            | is_left_cube_outside_aabb  # 或左侧立方体出界
            | is_right_cube_outside_aabb  # 或右侧立方体出界
        )  # 任一方块被抬起、越界，或夹爪 TCP 越出其 AABB 工作空间，即判定失败
