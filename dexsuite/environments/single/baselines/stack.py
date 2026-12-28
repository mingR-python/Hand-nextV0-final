"""Single-arm stack baseline environment.

The robot must stack three cubes into a stable tower with a fixed bottom,
middle, and top ordering.
"""
# 模块文档字符串：单臂叠放基线环境，机器人需把三个立方体按固定的底、中、顶顺序叠成稳定塔

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器，将环境登记到全局注册表
from dexsuite.environments.base_env import BaseEnv  # 基础环境基类
from dexsuite.utils.randomizers import sample_xy_k_noncolliding  # 采样 k 个互不碰撞 xy 位置的随机化工具

# Simulation
# 仿真参数配置
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 物理子步数
HORIZON = 600  # At 20hz this is 30 seconds（回合最大步数，20Hz 下为 30 秒）

# Task
# 任务相关常量
CUBE_SIZE = 0.05  # 立方体边长（米）

# Sampling
# 采样参数
BAND_XY = 0.2  # 采样带宽度（米）
MIN_SEP = 0.15  # 立方体间最小间距（米）
MAX_SEP = 0.45  # 立方体间最大间距（米）

# Success
# 成功判定参数
XY_PLACE_THR = 0.02  # xy 平面对齐容差（米）
Z_PLACE_THR = 0.01  # z 方向堆叠高度容差（米）


@register_env("stack")  # 将该环境以名字 "stack" 注册到全局环境注册表
class StackEnv(BaseEnv):  # 单臂叠放环境类，继承 BaseEnv
    """Stack three cubes into a tower (A on bottom, then B, then C)."""  # 类文档字符串：把三个立方体叠成塔（A 在底，其次 B，再是 C）

    def __init__(  # 构造函数
        self,
        *,
        robot=None,  # 机器人配置
        cameras=None,  # 相机配置
        sim=None,  # 仿真配置
        render_mode: str | None = None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kw,  # 透传给底层 genesis.Scene 的额外关键字参数
    ):
        """Initialize the environment.

        Args:
            robot: Robot options.
            cameras: Camera options.
            sim: Simulation options.
            render_mode: Rendering mode. Use "human" to open the viewer.
            seed: Optional random seed.
            scene_kw: Additional keyword arguments forwarded to the underlying genesis.Scene.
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
            **scene_kw,  # 透传额外场景参数
        )

    def _setup_scene(self) -> None:  # 场景搭建钩子：创建三个立方体实体
        """Create the three cube entities."""  # 方法文档字符串：创建三个立方体实体
        self.cube_a = self.scene.add_entity(  # 添加底层立方体 A 并保存引用
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 边长 CUBE_SIZE 的立方体几何
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.60, 0.12, 0.13)),  # 表面颜色（暗红）
        )
        self.cube_b = self.scene.add_entity(  # 添加中层立方体 B 并保存引用
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 边长 CUBE_SIZE 的立方体几何
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.29, 0.54, 0.75)),  # 表面颜色（蓝）
        )
        self.cube_c = self.scene.add_entity(  # 添加顶层立方体 C 并保存引用
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 边长 CUBE_SIZE 的立方体几何
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.18, 0.70, 0.35)),  # 表面颜色（绿）
        )

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子：采样互不碰撞的起始位置
        """Sample non-colliding start positions for the cubes.

        Args:
            envs_idx: Optional subset of environments to reset (batched sim).
        """
        # 方法文档字符串：为立方体采样互不碰撞的起始位置；envs_idx 为待复位的环境子集
        a_pos, b_pos, c_pos = sample_xy_k_noncolliding(  # 采样三个互不碰撞的位置
            self.world_aabb.half("x", "high"),  # 取工作空间 x 正半侧作为采样区域
            k=3,  # 采样 3 个位置
            band_xy=BAND_XY,  # 采样带宽度
            z=CUBE_SIZE * 0.5,  # 立方体中心高度（半高）
            min_sep=MIN_SEP,  # 最小间距
            max_sep=MAX_SEP,  # 最大间距
            env_idx=envs_idx,  # 指定要采样的环境子集
            mode="square",  # 方形带采样模式
            max_tries=32,  # 最大尝试次数
        )
        self.cube_a.set_pos(a_pos, envs_idx=envs_idx)  # 设置立方体 A 位置
        self.cube_b.set_pos(b_pos, envs_idx=envs_idx)  # 设置立方体 B 位置
        self.cube_c.set_pos(c_pos, envs_idx=envs_idx)  # 设置立方体 C 位置

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 提供额外观测
        """Expose cube poses in obs['state']['other']."""  # 方法文档字符串：将立方体位姿暴露到 obs['state']['other']
        return {  # 返回额外观测字典
            "cube_a_pos": self.cube_a.get_pos(),  # 立方体 A 位置
            "cube_b_pos": self.cube_b.get_pos(),  # 立方体 B 位置
            "cube_c_pos": self.cube_c.get_pos(),  # 立方体 C 位置
            "cube_a_quat": self.cube_a.get_quat(),  # 立方体 A 姿态四元数
            "cube_b_quat": self.cube_b.get_quat(),  # 立方体 B 姿态四元数
            "cube_c_quat": self.cube_c.get_quat(),  # 立方体 C 姿态四元数
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定
        """Check whether the cubes are stacked within position tolerances."""  # 方法文档字符串：检查立方体是否在位置容差内叠放成功
        cube_a_pos = obs["state"]["other"]["cube_a_pos"].reshape(-1, 3)  # 立方体 A 位置展平为 (B, 3)
        cube_b_pos = obs["state"]["other"]["cube_b_pos"].reshape(-1, 3)  # 立方体 B 位置展平为 (B, 3)
        cube_c_pos = obs["state"]["other"]["cube_c_pos"].reshape(-1, 3)  # 立方体 C 位置展平为 (B, 3)

        is_b_centered_on_a_xy = (  # 判断 B 在 xy 平面是否对齐 A 中心
            torch.norm(cube_a_pos[:, :2] - cube_b_pos[:, :2], dim=-1) < XY_PLACE_THR  # A、B 的 xy 距离小于容差
        )
        is_b_above_a_z = (  # 判断 B 是否在 A 上方正确高度
            torch.abs(cube_b_pos[:, 2] - (cube_a_pos[:, 2] + CUBE_SIZE)) < Z_PLACE_THR  # B 的 z 约等于 A 顶面
        ) & (cube_b_pos[:, 2] > cube_a_pos[:, 2])  # 且 B 的 z 高于 A

        is_c_centered_on_b_xy = (  # 判断 C 在 xy 平面是否对齐 B 中心
            torch.norm(cube_b_pos[:, :2] - cube_c_pos[:, :2], dim=-1) < XY_PLACE_THR  # B、C 的 xy 距离小于容差
        )

        is_c_above_b_z = (  # 判断 C 是否在 B 上方正确高度
            torch.abs(cube_c_pos[:, 2] - (cube_b_pos[:, 2] + CUBE_SIZE)) < Z_PLACE_THR  # C 的 z 约等于 B 顶面
        ) & (cube_c_pos[:, 2] > cube_b_pos[:, 2])  # 且 C 的 z 高于 B

        return (  # 返回四个条件同时满足的布尔结果
            is_b_centered_on_a_xy  # B 对齐 A
            & is_b_above_a_z  # 且 B 在 A 上方
            & is_c_centered_on_b_xy  # 且 C 对齐 B
            & is_c_above_b_z  # 且 C 在 B 上方
        )
