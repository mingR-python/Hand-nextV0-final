"""Bimanual mid-air stack rigid environment.

Two arms must stack one cube onto another while both objects are lifted off the
table.
"""
# 模块文档字符串：双臂空中堆叠刚体环境；双臂需在两物体都离桌的情况下把一个立方体叠到另一个上

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils.randomizers import sample_xy_k_noncolliding  # 采样 k 个互不碰撞的 XY 位置
from dexsuite.utils.workspace_utils import outside_aabb  # 判断点是否在 AABB 之外

# ---------- Simulation Constants ----------  # 仿真常量
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 每步子步数
HORIZON = 400  # 回合最大步数

# ---------- Task Constants ----------  # 任务常量
CUBE_SIZE_BOTTOM = 0.06  # 底层立方体边长（米）
CUBE_SIZE_TOP = 0.05  # 顶层立方体边长（米）
BAND_XY = 0.18  # 立方体出生区域带宽
MIN_SEP = 0.2  # 立方体最小间距（米）
MAX_SEP = 0.45  # 立方体最大间距（米）
XY_PLACE_THR = 0.02  # 水平对齐容差（米）
Z_PLACE_THR = 0.01  # 竖直间隙容差（米）

LIFT_THR = 0.08  # 提起高度阈值（米）


@register_env("bimanual_stack_mid_air")  # 注册环境名为 bimanual_stack_mid_air
class BimanualStackMidAirEnv(BaseEnv):  # 双臂空中堆叠环境类
    """Bimanual mid-air cube-stacking task."""
    # 类文档字符串：双臂空中立方体堆叠任务

    def __init__(  # 构造函数
        self,
        *,
        robot,  # 机器人配置
        cameras,  # 相机配置
        sim,  # 仿真配置
        render_mode: str | None = None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kw,  # 其余场景关键字参数
    ):
        super().__init__(  # 调用父类初始化
            robot_options=robot,  # 传入机器人配置
            cameras_options=cameras,  # 传入相机配置
            sim_options=sim,  # 传入仿真配置
            render_mode=render_mode,  # 传入渲染模式
            seed=seed,  # 传入随机种子
            sim_dt=SIM_DT,  # 传入仿真时间步长
            substeps=SUBSTEPS,  # 传入子步数
            horizon=HORIZON,  # 传入回合长度
            **scene_kw,  # 透传额外场景参数
        )

    def _setup_scene(self) -> None:  # 场景搭建钩子
        self.cube_a = self.scene.add_entity(  # 添加底层立方体 A
            gs.morphs.Box(size=(CUBE_SIZE_BOTTOM, CUBE_SIZE_BOTTOM, CUBE_SIZE_BOTTOM)),  # 使用盒子形态
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.60, 0.12, 0.13)),  # 红色表面
        )
        self.cube_b = self.scene.add_entity(  # 添加顶层立方体 B
            gs.morphs.Box(size=(CUBE_SIZE_TOP, CUBE_SIZE_TOP, CUBE_SIZE_TOP)),  # 使用盒子形态
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.29, 0.54, 0.75)),  # 蓝色表面
        )

        self.upper_x_box = self.world_aabb.half("x", "high")  # 取工作空间 X 轴上半区作为采样盒

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子
        # Sample 3 non colliding positions  # 采样 3 个互不碰撞的位置
        a_pos, b_pos, _ = sample_xy_k_noncolliding(  # 采样互不碰撞的位置
            self.upper_x_box,  # 采样盒
            k=3,  # 采样 3 个位置
            band_xy=BAND_XY,  # XY 带宽
            z=CUBE_SIZE_BOTTOM * 0.5,  # Z 为立方体半高
            min_sep=MIN_SEP,  # 最小间距
            max_sep=MAX_SEP,  # 最大间距
            env_idx=envs_idx,  # 环境索引
            mode="square",  # 方形采样
            max_tries=100,  # 最大尝试次数
        )

        self.cube_a.set_pos(a_pos, envs_idx=envs_idx)  # 设置立方体 A 位置
        self.cube_b.set_pos(b_pos, envs_idx=envs_idx)  # 设置立方体 B 位置

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测钩子
        return {  # 返回额外观测字典
            "cube_a_pos": self.cube_a.get_pos(),  # 立方体 A 位置
            "cube_b_pos": self.cube_b.get_pos(),  # 立方体 B 位置
            "cube_a_quat": self.cube_a.get_quat(),  # 立方体 A 四元数
            "cube_b_quat": self.cube_b.get_quat(),  # 立方体 B 四元数
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        # It doesn't matter which arm stacked them, as long as they are stacked correctly  # 不关心哪只手臂堆叠，只要堆叠正确即可

        cube_a_pos = obs["state"]["other"]["cube_a_pos"].reshape(-1, 3)  # 立方体 A 位置重塑为 (N,3)
        cube_b_pos = obs["state"]["other"]["cube_b_pos"].reshape(-1, 3)  # 立方体 B 位置重塑为 (N,3)

        is_b_centered_on_a_xy = (  # 判断 B 是否水平居中于 A
            torch.norm(cube_a_pos[:, :2] - cube_b_pos[:, :2], dim=-1) < XY_PLACE_THR  # XY 距离小于容差
        )
        # Check B is 1 cube height above A  # 检查 B 是否在 A 上方一个立方体高度处
        is_b_above_a_z = (  # 判断 B 是否在 A 上方合适高度
            torch.abs(cube_b_pos[:, 2] - (cube_a_pos[:, 2] + CUBE_SIZE_BOTTOM)) < Z_PLACE_THR  # B 的 Z 与 A 的 Z+底边长 之差小于容差
        )

        is_cube_a_lifted = (  # 判断立方体 A 是否被提起
            cube_a_pos[..., 2] >= LIFT_THR  # A 的 Z 不低于提起阈值
        )

        is_cube_b_lifted = (  # 判断立方体 B 是否被提起
            cube_b_pos[..., 2] >= LIFT_THR  # B 的 Z 不低于提起阈值
        )


        return (  # 所有条件同时满足才成功
            is_b_centered_on_a_xy  # B 水平居中于 A
            & is_b_above_a_z  # B 在 A 上方合适高度
            & is_cube_a_lifted  # A 被提起
            & is_cube_b_lifted  # B 被提起
        )

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定钩子
        # Failure if any cube is outside the workspace AABB  # 任一方块在工作空间 AABB 之外即失败
        cube_a_pos = obs["state"]["other"]["cube_a_pos"].reshape(-1, 3)  # 立方体 A 位置重塑为 (N,3)
        cube_b_pos = obs["state"]["other"]["cube_b_pos"].reshape(-1, 3)  # 立方体 B 位置重塑为 (N,3)

        is_cube_a_outside_aabb = outside_aabb(  # 判断 A 是否在 AABB 外
            cube_a_pos,  # A 位置
            self.world_aabb.min,  # AABB 下界
            self.world_aabb.max,  # AABB 上界
        )
        is_cube_b_outside_aabb = outside_aabb(  # 判断 B 是否在 AABB 外
            cube_b_pos,  # B 位置
            self.world_aabb.min,  # AABB 下界
            self.world_aabb.max,  # AABB 上界
        )


        return (  # 任一立方体在 AABB 外即失败
            is_cube_a_outside_aabb  # A 在外
            | is_cube_b_outside_aabb  # B 在外
        )  # 若任一方块在包围盒外，或夹爪 TCP 在其工作空间外，则为失败
