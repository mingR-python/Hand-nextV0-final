"""Single-arm fruit pick-and-place rigid environment.

The robot must place an apple into a bowl and leave it resting inside the bowl
region.
"""
# 模块文档字符串：单臂水果抓放刚体环境。机器人需把苹果放进碗中并让其静置在碗区域内部

from __future__ import annotations  # 启用延迟注解求值

import math  # 数学函数库（弧度换算等）
from typing import Any  # 任意类型占位符

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资产文件路径
from dexsuite.utils.randomizers import (  # 随机采样工具
    YawRandomizer,  # 偏航随机器
    sample_in_aabb_center_xyz_band,  # 在 AABB 内按中心带采样 XYZ
    sample_xy_k_noncolliding,  # 采样 k 个互不碰撞的 xy 点
)

# Simulation
# 仿真参数
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 2  # 每步子步数
HORIZON = 400  # 回合最大步数（20 Hz 下 20 秒）

# Success thresholds
# 成功判定阈值
XY_MARGIN = 0.04  # 水平方向裕量（米）
Z_TOL = 0.01  # 高度容差（米）


# Assets
# 资产路径
bowl_PATH = "kitchen/bowl"  # 碗资产路径
apple_PATH = "food/apple"  # 苹果资产路径
lemon_PATH = "food/lemon"  # 柠檬资产路径
# Resting checks
# 静置判定参数
REST_FRAMES = 5  # 静止所需连续步数
REST_VEL_THR = 0.05  # 静止线速度阈值（米/秒）
REST_ANG_THR = 0.50  # 静止角速度阈值（弧度/秒）

# Sampling
# 采样参数
bowl_Z = -0.025  # 碗采样高度（米）
fruit_Z = 0.03  # 水果采样高度（米）
bowl_XY_BAND = 0.12  # 碗采样带宽（米）
fruit_XY_BAND = 0.12  # 水果采样带宽（米）
YAW_DEG = 10.0  # 偏航随机范围（度）
MIN_SEP = 0.15  # 水果间最小间距（米）
MAX_SEP = 0.45  # 水果间最大间距（米）

@register_env("pick_place_fruit")  # 注册名为 pick_place_fruit 的环境
class PickPlaceappleEnv(BaseEnv):  # 抓放苹果环境类
    """Pick a apple and place it into a dish bowl."""
    # 类文档字符串：抓取苹果并放入碗中

    def __init__(  # 构造函数
        self,
        *,
        robot=None,  # 机器人配置
        cameras=None,  # 相机配置
        sim=None,  # 仿真配置
        render_mode: str | None = None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kw,  # 透传额外场景参数
    ):
        """Initialize the PickPlaceappleEnv environment."""
        # 方法文档字符串：初始化 PickPlaceappleEnv 环境
        super().__init__(  # 调用父类初始化
            robot_options=robot,  # 机器人配置
            cameras_options=cameras,  # 相机配置
            sim_options=sim,  # 仿真配置
            render_mode=render_mode,  # 渲染模式
            seed=seed,  # 随机种子
            sim_dt=SIM_DT,  # 仿真时间步长
            substeps=SUBSTEPS,  # 子步数
            horizon=HORIZON,  # 回合最大步数
            **scene_kw,  # 透传额外场景参数
        )


    def _setup_scene(self) -> None:  # 场景搭建钩子
        bowl_path = get_object_path(bowl_PATH)  # 获取碗资产路径
        apple_path = get_object_path(apple_PATH)  # 获取苹果资产路径
        lemon_path = get_object_path(lemon_PATH)  # 获取柠檬资产路径

        self.bowl = self.scene.add_entity(  # 添加碗实体
            morph=gs.morphs.MJCF(  # 用 MJCF 描述碗
                file=str(bowl_path),  # 碗资产文件
                scale=1.7,  # 缩放
                decimate = False,  # 不简化网格
                euler=(0.0, 0.0, 0.0),  # 初始欧拉角
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Plastic(  # 塑料表面
                color=(0.95, 0.95, 0.95),  # 颜色
                roughness=0.35,  # 粗糙度
                metallic=0.0,  # 金属度
                ior=1.47,  # 折射率
            ),
        )

        self.apple = self.scene.add_entity(  # 添加苹果实体
            morph=gs.morphs.MJCF(file=str(apple_path)),  # 用 MJCF 描述苹果
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self.lemon = self.scene.add_entity(  # 添加柠檬实体
            morph=gs.morphs.MJCF(file=str(lemon_path),  # 用 MJCF 描述柠檬
                                 scale=1.3,  # 缩放
                                 ),
            material=gs.materials.Rigid(),  # 刚体材质
            )
    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子


        bowl_box = self.world_aabb.half("y", "high")  # 取工作空间 y 高半区作为碗采样盒
        fruit_box = self.world_aabb.half("y", "low")  # 取工作空间 y 低半区作为水果采样盒
        bowl_pos = sample_in_aabb_center_xyz_band(  # 采样碗位置
            bowl_box,  # 碗采样盒
            band_xyz=(bowl_XY_BAND, bowl_XY_BAND, 0.0),  # x/y 带宽
            range_z=(bowl_Z, bowl_Z),  # z 固定高度
            env_idx=envs_idx,  # 环境索引
        )



        apple_pos, lemon_pose = sample_xy_k_noncolliding(  # 采样互不碰撞的苹果与柠檬位置
            fruit_box,  # 水果采样盒
            k=2,  # 采样 2 个点
            band_xy=(fruit_XY_BAND, fruit_XY_BAND, 0.0),  # x/y 带宽
            z=fruit_Z,  # 固定高度
            min_sep=MIN_SEP,  # 最小间距
            max_sep=MAX_SEP,  # 最大间距
            env_idx=envs_idx,  # 环境索引
            mode="square",  # 方形采样模式
            max_tries=32,  # 最大尝试次数
        )

        self.bowl.set_pos(bowl_pos, envs_idx=envs_idx)  # 设置碗位置
        self.apple.set_pos(apple_pos, envs_idx=envs_idx)  # 设置苹果位置
        self.lemon.set_pos(lemon_pose, envs_idx=envs_idx)  # 设置柠檬位置

        yaw_half_range_rad = math.radians(YAW_DEG)  # 偏航半范围转弧度
        yaw_randomizer = YawRandomizer(  # 创建偏航随机器
            yaw_range=(-yaw_half_range_rad, yaw_half_range_rad),  # 偏航范围
        )
        bowl_quat = yaw_randomizer.quat(env_idx=envs_idx)  # 生成碗随机姿态
        apple_quat = yaw_randomizer.quat(env_idx=envs_idx)  # 生成苹果随机姿态
        lemon_quat = yaw_randomizer.quat(env_idx=envs_idx)  # 生成柠檬随机姿态
        self.bowl.set_quat(bowl_quat, envs_idx=envs_idx, relative=True)  # 相对设置碗姿态
        self.apple.set_quat(apple_quat, envs_idx=envs_idx, relative=True)  # 相对设置苹果姿态
        self.lemon.set_quat(lemon_quat, envs_idx=envs_idx, relative=True)  # 相对设置柠檬姿态

    def _get_extra_obs(self) -> dict[str, Any]:  # 额外观测钩子
        bowl_aabb = self.bowl.get_AABB()  # 获取碗的 AABB
        if bowl_aabb.ndim == 2:  # 单环境（二维）
            bowl_aabb_min, bowl_aabb_max = bowl_aabb[0], bowl_aabb[1]  # 直接解包下界与上界
            bowl_top_z = bowl_aabb_max[2:3]  # 取顶面 z（保持 (1,) 避免标量）
        else:  # 多环境（三维）
            bowl_aabb_min, bowl_aabb_max = bowl_aabb[:, 0, :], bowl_aabb[:, 1, :]  # 按批次解包下界与上界
            bowl_top_z = bowl_aabb_max[..., 2]  # 取顶面 z

        return {  # 返回额外观测字典
            "bowl_pos": self.bowl.get_pos(),  # 碗位置
            "bowl_quat": self.bowl.get_quat(),  # 碗姿态
            "bowl_aabb_lo": bowl_aabb_min,  # 碗包围盒下界
            "bowl_aabb_hi": bowl_aabb_max,  # 碗包围盒上界
            "bowl_inner_lo": bowl_aabb_min[..., :2] + XY_MARGIN,  # 碗内区域下界
            "bowl_inner_hi": bowl_aabb_max[..., :2] - XY_MARGIN,  # 碗内区域上界
            "bowl_top_z": bowl_top_z,  # 碗顶面高度
            "apple_pos": self.apple.get_pos(),  # 苹果位置
            "apple_quat": self.apple.get_quat(),  # 苹果姿态
            "apple_vel": self.apple.get_vel(),  # 苹果线速度
            "apple_ang": self.apple.get_ang(),  # 苹果角速度
            "lemon_pos": self.lemon.get_pos(),  # 柠檬位置
            "lemon_quat": self.lemon.get_quat(),  # 柠檬姿态
            "lemon_vel": self.lemon.get_vel(),  # 柠檬线速度
            "lemon_ang": self.lemon.get_ang(),  # 柠檬角速度
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        """Return True when the apple has rested in the bowl for REST_FRAMES steps."""
        # 方法文档字符串：苹果在碗内静置 REST_FRAMES 步即返回 True
        other = obs["state"]["other"]  # 取额外观测
        apple_pos = other["apple_pos"].reshape(-1, 3)  # 苹果位置整形
        lemon_pos = other["lemon_pos"].reshape(-1, 3)  # 柠檬位置整形
        tcp = obs["state"]["gripper"]["tcp_pos"].reshape(-1, 3)  # 工具中心点位置整形

        inner_lo = other["bowl_inner_lo"].reshape(-1, 2)  # 碗内区域下界整形
        inner_hi = other["bowl_inner_hi"].reshape(-1, 2)  # 碗内区域上界整形
        bowl_lo = other["bowl_aabb_lo"].reshape(-1, 3)  # 碗包围盒下界整形
        bowl_hi = other["bowl_aabb_hi"].reshape(-1, 3)  # 碗包围盒上界整形
        bowl_top_z = other["bowl_top_z"].reshape(-1)  # 碗顶面高度整形

        apple_inside_xy = (  # 苹果水平位置是否在碗内
            (apple_pos[:, 0] >= inner_lo[:, 0])  # x 不低于下界
            & (apple_pos[:, 0] <= inner_hi[:, 0])  # x 不高于上界
            & (apple_pos[:, 1] >= inner_lo[:, 1])  # y 不低于下界
            & (apple_pos[:, 1] <= inner_hi[:, 1])  # y 不高于上界
        )
        lemon_inside_xy = (  # 柠檬水平位置是否在碗内
            (lemon_pos[:, 0] >= inner_lo[:, 0])  # x 不低于下界
            & (lemon_pos[:, 0] <= inner_hi[:, 0])  # x 不高于上界
            & (lemon_pos[:, 1] >= inner_lo[:, 1])  # y 不低于下界
            & (lemon_pos[:, 1] <= inner_hi[:, 1])  # y 不高于上界
        )
        z_ok_apple = (bowl_top_z  - apple_pos[:, 2]  >= Z_TOL) & (apple_pos[:,2] > 0)  # 苹果低于碗口且高于桌面
        z_ok_lemon = (bowl_top_z  - lemon_pos[:, 2]  >= Z_TOL) & (lemon_pos[:,2] > 0)  # 柠檬低于碗口且高于桌面
        tcp_inside_bowl = (  # 工具中心点是否在碗包围盒内
            (tcp[:, 0] >= bowl_lo[:, 0])  # x 不低于下界
            & (tcp[:, 0] <= bowl_hi[:, 0])  # x 不高于上界
            & (tcp[:, 1] >= bowl_lo[:, 1])  # y 不低于下界
            & (tcp[:, 1] <= bowl_hi[:, 1])  # y 不高于上界
            & (tcp[:, 2] >= bowl_lo[:, 2])  # z 不低于下界
            & (tcp[:, 2] <= bowl_hi[:, 2])  # z 不高于上界
        )
        tcp_clear = ~tcp_inside_bowl  # 工具中心点不在碗内（已松手撤出）


        return tcp_clear & apple_inside_xy & lemon_inside_xy & z_ok_apple & z_ok_lemon  # 全部条件满足即成功
