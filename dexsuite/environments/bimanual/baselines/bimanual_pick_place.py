"""Bimanual pick-and-place baseline environment.

Each arm must move its own cube to a matching goal marker.
"""
# 模块文档字符串：双臂抓放基线环境，每只手臂须把各自的立方体移到对应的目标标记处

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
HORIZON = 300  # 回合最大步数（截断长度）

# Task
# 任务参数区
CUBE_SIZE = 0.05  # 立方体边长（米）
GOAL_R = 0.02  # 目标标记球半径（米）
GOAL_Z = 0.01  # 目标标记球中心高度（米，使其半嵌入桌面）

# Sampling
# 采样参数区
GOAL_BAND = 0.07  # 目标采样带半径（米）
CUBE_BAND = 0.10  # 立方体采样带半径：围绕 AABB 中心的 5 厘米半径带

# Success
# 成功判定区
SUCCESS_THR = 0.03  # 成功判定距离阈值（米）


@register_env("bimanual_pick_place")  # 以名字 "bimanual_pick_place" 注册本环境
class BimanualPickPlaceEnv(BaseEnv):  # 双臂抓放环境类，继承 BaseEnv
    """Pick and place two cubes to their respective goal markers."""
    # 类文档字符串：抓取并放置两个立方体到各自目标标记

    def __init__(  # 构造函数
        self,
        *,
        robot,  # 机器人配置（关键字参数）
        cameras,  # 相机配置
        sim,  # 仿真配置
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

        goal_quadrant_left_aabb = (  # 计算左侧目标的象限包围盒（y 高半区、x 右半区）
            self.world_aabb.half(axis="y", side="high")  # 先取 y 高半区
            .half(axis="x", side="right")  # 再取 x 右半区
            .half(axis="y", side="high")  # 再取 y 高半区（连续细分）
        )
        goal_quadrant_left_center_xyz = goal_quadrant_left_aabb.center()  # 取象限中心 xyz (3,)

        goal_left_center_xy = torch.stack(  # 提取中心 xy 坐标堆叠为张量
            (goal_quadrant_left_center_xyz[0], goal_quadrant_left_center_xyz[1]),  # x、y 分量
            dim=0,  # 沿第 0 维堆叠
        ).to(self.device)  # 移到计算设备
        goal_left_z_tensor = torch.tensor(GOAL_Z, device=self.device, dtype=torch.float32)  # 目标 z 高度张量
        self.goal_left_pos_fixed = torch.cat(  # 拼接得到固定的左目标锚点 (3,)
            (goal_left_center_xy, goal_left_z_tensor.view(1)),  # xy 与 z 拼接
            dim=0,  # 沿第 0 维拼接
        )  # (3,)

        self.right_cube = self.scene.add_entity(  # 添加右侧立方体实体
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 盒体几何
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self.goal_right = self.scene.add_entity(  # 添加右侧目标标记实体
            gs.morphs.Sphere(radius=GOAL_R, fixed=True, collision=False),  # 固定无碰撞小球
            surface=gs.surfaces.Default(color=(0.0, 1.0, 0.0)),  # 绿色表面
        )

        goal_quadrant_right_aabb = (  # 计算右侧目标的象限包围盒（y 低半区、x 右半区）
            self.world_aabb.half(axis="y", side="low")  # 先取 y 低半区
            .half(axis="x", side="right")  # 再取 x 右半区
            .half(axis="y", side="low")  # 再取 y 低半区
        )
        goal_quadrant_right_center_xyz = goal_quadrant_right_aabb.center()  # 取象限中心 xyz (3,)

        goal_right_center_xy = torch.stack(  # 提取中心 xy 坐标堆叠为张量
            (goal_quadrant_right_center_xyz[0], goal_quadrant_right_center_xyz[1]),  # x、y 分量
            dim=0,  # 沿第 0 维堆叠
        ).to(self.device)  # 移到计算设备
        goal_right_z_tensor = torch.tensor(GOAL_Z, device=self.device, dtype=torch.float32)  # 目标 z 高度张量
        self.goal_right_pos_fixed = torch.cat(  # 拼接得到固定的右目标锚点 (3,)
            (goal_right_center_xy, goal_right_z_tensor.view(1)),  # xy 与 z 拼接
            dim=0,  # 沿第 0 维拼接
        )  # (3,)

        # Precompute fixed goal anchors for left/right halves
        # 预计算左右半区固定的目标锚点

        self.cube_z = float(CUBE_SIZE * 0.5)  # 立方体半高，用于使其底贴桌（米）

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子：重新采样立方体与目标
        # Sample cubes: left on +Y side, right on -Y side of the workspace
        # 采样立方体：左侧在 +Y 侧，右侧在 -Y 侧
        left_cube_pos = sample_in_aabb_center_xy_band(  # 在高 y 半区采样左侧立方体位置
            self.world_aabb.half(axis="y", side="high"),  # y 高半区
            band_xy=CUBE_BAND,  # 采样带半径
            z=self.cube_z,  # 中心高度
            env_idx=envs_idx,  # 环境索引
            mode="circle",  # 圆形采样模式
        )
        right_cube_pos = sample_in_aabb_center_xy_band(  # 在低 y 半区采样右侧立方体位置
            self.world_aabb.half(axis="y", side="low"),  # y 低半区
            band_xy=CUBE_BAND,  # 采样带半径
            z=self.cube_z,  # 中心高度
            env_idx=envs_idx,  # 环境索引
            mode="circle",  # 圆形采样模式
        )
        self.left_cube.set_pos(left_cube_pos, envs_idx=envs_idx)  # 设置左侧立方体位置
        self.right_cube.set_pos(right_cube_pos, envs_idx=envs_idx)  # 设置右侧立方体位置

        # Sample goals per side (left/right)
        # 为每侧（左/右）采样目标位置
        goal_quadrant_left_aabb = (  # 重新计算左侧目标象限包围盒
            self.world_aabb.half(axis="y", side="high")  # y 高半区
            .half(axis="x", side="right")  # x 右半区
            .half(axis="y", side="high")  # y 高半区
        )
        goal_left_position = sample_in_aabb_center_xy_band(  # 在左象限采样目标位置
            goal_quadrant_left_aabb,  # 左象限包围盒
            band_xy=GOAL_BAND,  # 采样带半径
            z=GOAL_Z,  # 目标高度
            env_idx=envs_idx,  # 环境索引
            mode="circle",  # 圆形采样模式
        )
        goal_quadrant_right_aabb = (  # 重新计算右侧目标象限包围盒
            self.world_aabb.half(axis="y", side="low")  # y 低半区
            .half(axis="x", side="right")  # x 右半区
            .half(axis="y", side="low")  # y 低半区
        )
        goal_right_position = sample_in_aabb_center_xy_band(  # 在右象限采样目标位置
            goal_quadrant_right_aabb,  # 右象限包围盒
            band_xy=GOAL_BAND,  # 采样带半径
            z=GOAL_Z,  # 目标高度
            env_idx=envs_idx,  # 环境索引
            mode="circle",  # 圆形采样模式
        )

        self.goal_left.set_pos(goal_left_position, envs_idx=envs_idx)  # 设置左侧目标位置
        self.goal_right.set_pos(goal_right_position, envs_idx=envs_idx)  # 设置右侧目标位置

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
        left_distance_to_goal = torch.norm(left_cube_position - goal_left_position, dim=-1)  # 左侧立方体到目标距离

        right_cube_position = obs["state"]["other"]["right_cube_pos"].reshape(-1, 3)  # 右侧立方体位置 (B,3)
        goal_right_position = obs["state"]["other"]["goal_right_pos"].reshape(-1, 3)  # 右侧目标位置 (B,3)
        right_distance_to_goal = torch.norm(  # 右侧立方体到目标距离
            right_cube_position - goal_right_position,  # 位置差
            dim=-1,  # 沿最后一维求范数
        )

        return (left_distance_to_goal < SUCCESS_THR) & (right_distance_to_goal < SUCCESS_THR)  # 两侧都小于阈值即成功

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定钩子
        left_cube_pos = obs["state"]["other"]["left_cube_pos"].reshape(-1, 3)  # 左侧立方体位置 (B,3)
        right_cube_pos = obs["state"]["other"]["right_cube_pos"].reshape(-1, 3)  # 右侧立方体位置 (B,3)

        is_left_cube_outside_aabb = outside_aabb(  # 左侧立方体是否出界
            left_cube_pos,  # 左侧位置
            self.world_aabb.min,  # 包围盒下界
            self.world_aabb.max,  # 包围盒上界
        )
        is_right_cube_outside_aabb = outside_aabb(  # 右侧立方体是否出界
            right_cube_pos, self.world_aabb.min, self.world_aabb.max,  # 右侧位置与包围盒边界
        )

        return (  # 返回是否失败
            self._is_tcp_outside_workspace(obs)  # TCP 出界
            | is_left_cube_outside_aabb  # 或左侧立方体出界
            | is_right_cube_outside_aabb  # 或右侧立方体出界
        )
