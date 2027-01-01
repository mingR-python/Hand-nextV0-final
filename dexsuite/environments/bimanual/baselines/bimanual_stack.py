"""Bimanual stack baseline environment.

Two arms share a workspace and must stack three cubes into a tower.
"""
# 模块文档字符串：双臂堆叠基线环境，双臂共享工作空间，须将三个立方体堆成塔

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境基类
from dexsuite.utils.randomizers import sample_xy_k_noncolliding  # 采样 k 个互不碰撞的 xy 位置
from dexsuite.utils.workspace_utils import outside_aabb  # 判断点是否在 AABB 包围盒外

# ---------- Simulation Constants ----------
# 仿真常量区
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 每个时间步的子步数
HORIZON = 400  # 回合最大步数（截断长度）

# ---------- Task Constants ----------
# 任务常量区
CUBE_SIZE = 0.05  # 立方体边长（米）
BAND_XY = 0.25  # 立方体出生区域半径（米）
MIN_SEP = 0.15  # 立方体间最小间距（米）
MAX_SEP = 0.45  # 立方体间最大间距（米）
XY_PLACE_THR = 0.02  # 水平对齐容差（米）
Z_PLACE_THR = 0.01  # 垂直间隙容差（米）


@register_env("bimanual_stack")  # 以名字 "bimanual_stack" 注册本环境
class BimanualStackEnv(BaseEnv):  # 双臂堆叠环境类，继承 BaseEnv
    """Bimanual cube-stacking baseline task."""
    # 类文档字符串：双臂立方体堆叠基线任务

    def __init__(  # 构造函数
        self,
        *,
        robot,  # 机器人配置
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

    def _setup_scene(self) -> None:  # 场景搭建钩子：添加三个立方体
        self.cube_a = self.scene.add_entity(  # 添加立方体 A 实体
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 盒体几何
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.60, 0.12, 0.13)),  # 红色表面
        )
        self.cube_b = self.scene.add_entity(  # 添加立方体 B 实体
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 盒体几何
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.29, 0.54, 0.75)),  # 蓝色表面
        )
        self.cube_c = self.scene.add_entity(  # 添加立方体 C 实体
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 盒体几何
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.18, 0.70, 0.35)),  # 绿色表面
        )

        self.upper_x_box = self.world_aabb.half("x", "high")  # 取工作空间 x 高半区作为立方体出生区域

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子：重新采样立方体位置
        # Sample 3 non colliding positions
        # 采样 3 个互不碰撞的位置
        a_pos, b_pos, c_pos = sample_xy_k_noncolliding(  # 采样 3 个不碰撞位置并解包
            self.upper_x_box,  # 采样区域
            k=3,  # 采样数量
            band_xy=BAND_XY,  # 采样带半径
            z=CUBE_SIZE * 0.5,  # 中心高度为半边长
            min_sep=MIN_SEP,  # 最小间距
            max_sep=MAX_SEP,  # 最大间距
            env_idx=envs_idx,  # 环境索引
            mode="square",  # 方形采样模式
            max_tries=100,  # 最大尝试次数
        )

        self.cube_a.set_pos(a_pos, envs_idx=envs_idx)  # 设置立方体 A 位置
        self.cube_b.set_pos(b_pos, envs_idx=envs_idx)  # 设置立方体 B 位置
        self.cube_c.set_pos(c_pos, envs_idx=envs_idx)  # 设置立方体 C 位置

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测钩子
        return {  # 返回额外观测字典
            "cube_a_pos": self.cube_a.get_pos(),  # 立方体 A 位置
            "cube_b_pos": self.cube_b.get_pos(),  # 立方体 B 位置
            "cube_c_pos": self.cube_c.get_pos(),  # 立方体 C 位置
            "cube_a_quat": self.cube_a.get_quat(),  # 立方体 A 姿态四元数
            "cube_b_quat": self.cube_b.get_quat(),  # 立方体 B 姿态四元数
            "cube_c_quat": self.cube_c.get_quat(),  # 立方体 C 姿态四元数
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        # It doesn't matter which arm stacked them, as long as they are stacked correctly
        # 不关心是哪只手臂堆的，只要堆叠正确即可

        cube_a_pos = obs["state"]["other"]["cube_a_pos"].reshape(-1, 3)  # 立方体 A 位置 (B,3)
        cube_b_pos = obs["state"]["other"]["cube_b_pos"].reshape(-1, 3)  # 立方体 B 位置 (B,3)
        cube_c_pos = obs["state"]["other"]["cube_c_pos"].reshape(-1, 3)  # 立方体 C 位置 (B,3)

        is_b_centered_on_a_xy = (  # 判断 B 是否在 A 上方水平居中
            torch.norm(cube_a_pos[:, :2] - cube_b_pos[:, :2], dim=-1) < XY_PLACE_THR  # 水平距离小于阈值
        )
        # Check B is 1 cube height above A
        # 检查 B 是否在 A 上方一个立方体高度处
        is_b_above_a_z = (  # 判断 B 是否在 A 上方一个立方体高度处
            torch.abs(cube_b_pos[:, 2] - (cube_a_pos[:, 2] + CUBE_SIZE)) < Z_PLACE_THR  # 垂直间距接近 CUBE_SIZE
        )

        is_c_centered_on_b_xy = (  # 判断 C 是否在 B 上方水平居中
            torch.norm(cube_b_pos[:, :2] - cube_c_pos[:, :2], dim=-1) < XY_PLACE_THR  # 水平距离小于阈值
        )
        # Check C is 1 cube height above B
        # 检查 C 是否在 B 上方一个立方体高度处
        is_c_above_b_z = (  # 判断 C 是否在 B 上方一个立方体高度处
            torch.abs(cube_c_pos[:, 2] - (cube_b_pos[:, 2] + CUBE_SIZE)) < Z_PLACE_THR  # 垂直间距接近 CUBE_SIZE
        )

        return (  # 返回是否所有堆叠条件同时满足
            is_b_centered_on_a_xy  # B 在 A 上方水平居中
            & is_b_above_a_z  # 且 B 在 A 上方正确高度
            & is_c_centered_on_b_xy  # 且 C 在 B 上方水平居中
            & is_c_above_b_z  # 且 C 在 B 上方正确高度
        )

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定钩子
        # Failure if any cube is outside the workspace AABB
        # 若任一方块越出工作空间 AABB 即失败
        cube_a_pos = obs["state"]["other"]["cube_a_pos"].reshape(-1, 3)  # 立方体 A 位置 (B,3)
        cube_b_pos = obs["state"]["other"]["cube_b_pos"].reshape(-1, 3)  # 立方体 B 位置 (B,3)
        cube_c_pos = obs["state"]["other"]["cube_c_pos"].reshape(-1, 3)  # 立方体 C 位置 (B,3)

        is_cube_a_outside_aabb = outside_aabb(  # 立方体 A 是否出界
            cube_a_pos,  # A 位置
            self.world_aabb.min,  # 包围盒下界
            self.world_aabb.max,  # 包围盒上界
        )
        is_cube_b_outside_aabb = outside_aabb(  # 立方体 B 是否出界
            cube_b_pos,  # B 位置
            self.world_aabb.min,  # 包围盒下界
            self.world_aabb.max,  # 包围盒上界
        )
        is_cube_c_outside_aabb = outside_aabb(  # 立方体 C 是否出界
            cube_c_pos,  # C 位置
            self.world_aabb.min,  # 包围盒下界
            self.world_aabb.max,  # 包围盒上界
        )

        return (  # 返回是否失败
            is_cube_a_outside_aabb  # 立方体 A 出界
            | is_cube_b_outside_aabb  # 或立方体 B 出界
            | is_cube_c_outside_aabb  # 或立方体 C 出界
            | self._is_tcp_outside_workspace(obs)  # 或夹爪 TCP 越出其 AABB 工作空间
        )  # 任一方块出界或 TCP 出界即判定失败
