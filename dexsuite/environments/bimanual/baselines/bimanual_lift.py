"""Bimanual lift baseline environment.

Each arm must lift its own cube to a goal marker above the spawn position.
"""
# 模块文档字符串：双臂抬升基线环境，每只手臂须把各自的立方体抬到出生点上方目标标记处

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库
from torch import Tensor  # Tensor 类型别名，用于类型标注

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
GOAL_UP = 0.20 + CUBE_SIZE / 2.0  # 目标高度 = 0.20 米加半块立方体（使目标在出生点正上方）
LIFT_EPS = 0.01  # 抬升成功的 z 向容差（米）

# Success
# 成功判定区
SUCCESS_XY_THRES = 0.05  # 判定立方体水平对齐的 XY 距离阈值（米）

# Reward shaping (kept for tuning; not all are used directly)
# 奖励塑形参数（保留用于调参；并非全部直接使用）
CENTER_BAND = 0.25  # 中心采样带半宽
TCP_THR = 0.05  # 工具中心点阈值
STD = 0.3  # 标准差参数

POS_TRACK_W = -0.20  # 末端位置跟踪奖励权重
POS_FINE_W = +0.10  # 末端精细位置跟踪奖励权重
GRSP_W = 0.5  # 抓取奖励权重
LIFT_W = 1.0  # 抬升奖励权重
FINE_THRESH = 0.05  # 精细项触发阈值（米）：距离小于 5 厘米时触发
ACT_RATE_W = -1.0e-4  # 动作变化率惩罚权重（对 ||a - a_prev||^2）
JOINT_VEL_W = -1.0e-4  # 关节速度惩罚权重（对 ||qdot||^2）
SUCCESS_THRESHOLD = 0.03  # 成功阈值 3 厘米（同 docstring）
SUCCESS_BONUS = 1.0  # 成功时的一次性奖励（可选）
TIME_PENALTY = 1.0e-3  # 每步的小额时间惩罚


@register_env("bimanual_lift")  # 以名字 "bimanual_lift" 注册本环境
class BimanualLiftEnv(BaseEnv):  # 双臂抬升环境类，继承 BaseEnv
    """Lift two cubes (left/right) to a fixed height above their spawns."""
    # 类文档字符串：将两个立方体（左/右）抬到各自出生点上方固定高度

    def __init__(  # 构造函数
        self,
        *,
        robot=None,  # 机器人配置（关键字参数）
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
        self.right_cube = self.scene.add_entity(  # 添加右侧立方体实体
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 用边长 CUBE_SIZE 的盒体几何
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.10, 0.24, 0.84)),  # 蓝色表面
        )
        self.goal_right = self.scene.add_entity(  # 添加右侧目标标记实体
            gs.morphs.Sphere(radius=GOAL_R, fixed=True, collision=False),  # 固定无碰撞的小球
            surface=gs.surfaces.Default(color=(0.0, 1.0, 0.0)),  # 绿色表面
        )

        self.left_cube = self.scene.add_entity(  # 添加左侧立方体实体
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 盒体几何
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.90, 0.76, 0.16)),  # 黄色表面
        )
        self.goal_left = self.scene.add_entity(  # 添加左侧目标标记实体
            gs.morphs.Sphere(radius=GOAL_R, fixed=True, collision=False),  # 固定无碰撞的小球
            surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0)),  # 红色表面
        )

    def _on_episode_start(self, envs_idx: Tensor | None) -> None:  # 回合开始钩子：重新采样初始位置
        # cubes start on the table; each side lifts its own cube straight up
        # 立方体从桌面开始；每侧把各自的立方体垂直抬起
        cube_pos_right = sample_in_aabb_center_xy_band(  # 在低 y 半区采样右侧立方体位置
            self.world_aabb.half("y", "low"),  # 取工作空间 y 轴低半区
            band_xy=(0.1, 0.25),  # xy 采样带范围
            z=CUBE_SIZE / 2.0,  # 使立方体底贴桌（中心高为半边长）
            env_idx=envs_idx,  # 要复位的环境索引
            mode="square",  # 方形采样模式
        )
        self.right_cube.set_pos(cube_pos_right, envs_idx=envs_idx)  # 设置右侧立方体位置
        goal_pos_right = cube_pos_right + torch.as_tensor(  # 目标位置 = 立方体位置上方 GOAL_UP 处
            [0.0, 0.0, GOAL_UP],  # z 向偏移 GOAL_UP
            device=cube_pos_right.device,  # 与立方体位置同设备
            dtype=cube_pos_right.dtype,  # 与立方体位置同类型
        )
        self.goal_right.set_pos(goal_pos_right, envs_idx=envs_idx)  # 设置右侧目标位置

        cube_pos_left = sample_in_aabb_center_xy_band(  # 在高 y 半区采样左侧立方体位置
            self.world_aabb.half("y", "high"),  # 取工作空间 y 轴高半区
            band_xy=(0.1, 0.25),  # xy 采样带范围
            z=CUBE_SIZE / 2.0,  # 中心高为半边长
            env_idx=envs_idx,  # 要复位的环境索引
            mode="square",  # 方形采样模式
        )
        self.left_cube.set_pos(cube_pos_left, envs_idx=envs_idx)  # 设置左侧立方体位置
        goal_pos_left = cube_pos_left + torch.as_tensor(  # 目标位置 = 立方体位置上方 GOAL_UP 处
            [0.0, 0.0, GOAL_UP],  # z 向偏移 GOAL_UP
            device=cube_pos_left.device,  # 与立方体位置同设备
            dtype=cube_pos_left.dtype,  # 与立方体位置同类型
        )
        self.goal_left.set_pos(goal_pos_left, envs_idx=envs_idx)  # 设置左侧目标位置

    def _get_extra_obs(self) -> dict[str, Tensor]:  # 额外观测钩子：返回立方体与目标状态
        return {  # 返回额外观测字典
            "right_cube_pos": self.right_cube.get_pos(),  # 右侧立方体位置
            "right_cube_quat": self.right_cube.get_quat(),  # 右侧立方体姿态四元数
            "target_right_pos": self.goal_right.get_pos(),  # 右侧目标位置
            "left_cube_pos": self.left_cube.get_pos(),  # 左侧立方体位置
            "left_cube_quat": self.left_cube.get_quat(),  # 左侧立方体姿态四元数
            "target_left_pos": self.goal_left.get_pos(),  # 左侧目标位置
        }

    def _is_success(self, obs) -> Tensor:  # 成功判定钩子
        left_cube_position = obs["state"]["other"]["left_cube_pos"]  # 取出左侧立方体位置
        left_target_position = obs["state"]["other"]["target_left_pos"]  # 取出左侧目标位置
        right_cube_position = obs["state"]["other"]["right_cube_pos"]  # 取出右侧立方体位置
        right_target_position = obs["state"]["other"]["target_right_pos"]  # 取出右侧目标位置
        # Success if cube height reaches the target height (with tolerance).
        # 若立方体高度达到目标高度（含容差）即成功
        target_z = GOAL_UP - LIFT_EPS  # 成功所需的最小 z 高度（减去容差）

        is_left_height_reached = left_cube_position[..., 2] >= target_z  # 左侧是否达到目标高度
        xy_dist_left = torch.linalg.norm(  # 计算左侧立方体与目标的水平距离
            left_cube_position[..., :2] - left_target_position[..., :2],  # xy 坐标差
            dim=-1,  # 沿最后一维求范数
        )
        # success if xy distance is below threshold
        # 若水平距离低于阈值即成功
        is_left_xy_aligned = xy_dist_left <= SUCCESS_XY_THRES  # 左侧是否水平对齐

        is_right_height_reached = right_cube_position[..., 2] >= target_z  # 右侧是否达到目标高度
        xy_dist_right = torch.linalg.norm(  # 计算右侧立方体与目标的水平距离
            right_cube_position[..., :2] - right_target_position[..., :2],  # xy 坐标差
            dim=-1,  # 沿最后一维求范数
        )
        # success if xy distance is below threshold
        # 若水平距离低于阈值即成功
        is_right_xy_aligned = xy_dist_right <= SUCCESS_XY_THRES  # 右侧是否水平对齐

        return (  # 返回是否所有条件同时满足
            is_left_xy_aligned  # 左侧水平对齐
            & is_left_height_reached  # 且左侧达到高度
            & is_right_xy_aligned  # 且右侧水平对齐
            & is_right_height_reached  # 且右侧达到高度
        )

    def _is_failure(self, obs) -> Tensor:  # 失败判定钩子
        left_cube_pos = obs["state"]["other"]["left_cube_pos"].reshape(-1, 3)  # 左侧立方体位置展平为 (B,3)
        right_cube_pos = obs["state"]["other"]["right_cube_pos"].reshape(-1, 3)  # 右侧立方体位置展平为 (B,3)
        left_out = outside_aabb(left_cube_pos, self.world_aabb.min, self.world_aabb.max)  # 左侧立方体是否出界
        right_out = outside_aabb(  # 右侧立方体是否出界
            right_cube_pos, self.world_aabb.min, self.world_aabb.max,  # 传入位置与包围盒边界
        )

        return self._is_tcp_outside_workspace(obs) | left_out | right_out  # TCP 出界或任一方块出界即失败
