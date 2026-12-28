"""Single-arm mug pick-and-place rigid environment.

The robot must place a mug into a dish rack and leave it resting inside the
rack region.
"""
# 模块文档字符串：单臂杯子抓放刚体环境。机器人需把杯子放进碗架并让其静置在碗架区域内部

from __future__ import annotations  # 启用延迟注解求值

import math  # 数学函数库（弧度换算等）
from typing import Any  # 任意类型占位符

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资产文件路径
from dexsuite.utils.randomizers import YawRandomizer, sample_in_aabb_center_xyz_band  # 偏航随机器与 AABB 中心带采样

# Simulation
# 仿真参数
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 2  # 每步子步数
HORIZON = 400  # 回合最大步数（20 Hz 下 20 秒）

# Success thresholds
# 成功判定阈值
XY_MARGIN = 0.04  # 水平方向裕量（米）
Z_TOL = 0.05  # 高度容差（米）

# Assets
# 资产路径
RACK_PATH = "kitchen/dish_rack"  # 碗架资产路径
MUG_PATH = "kitchen/mug"  # 杯子资产路径

# Resting checks
# 静置判定参数
REST_FRAMES = 5  # 静止所需连续步数
REST_VEL_THR = 0.05  # 静止线速度阈值（米/秒）
REST_ANG_THR = 0.50  # 静止角速度阈值（弧度/秒）

# Sampling
# 采样参数
RACK_Z = 0.085  # 碗架采样高度（米）
MUG_Z = 0.05  # 杯子采样高度（米）
RACK_XY_BAND = 0.12  # 碗架采样带宽（米）
MUG_XY_BAND = 0.12  # 杯子采样带宽（米）
YAW_DEG = 10.0  # 偏航随机范围（度）


@register_env("pick_place_mug")  # 注册名为 pick_place_mug 的环境
class PickPlaceMugEnv(BaseEnv):  # 抓放杯子环境类
    """Pick a mug and place it into a dish rack."""
    # 类文档字符串：抓取杯子并放入碗架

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
        """Initialize the PickPlaceMugEnv environment."""
        # 方法文档字符串：初始化 PickPlaceMugEnv 环境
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
        rack_path = get_object_path(RACK_PATH)  # 获取碗架资产路径
        mug_path = get_object_path(MUG_PATH)  # 获取杯子资产路径

        self.rack = self.scene.add_entity(  # 添加碗架实体
            morph=gs.morphs.MJCF(  # 用 MJCF 描述碗架
                file=str(rack_path),  # 碗架资产文件
                batch_fixed_verts=True,  # 批量复位时按环境更新固定体位姿
                scale=0.8,  # 缩放
                euler=(90.0, 0.0, 0.0),  # 初始欧拉角
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Plastic(  # 塑料表面
                color=(0.95, 0.95, 0.95),  # 颜色
                roughness=0.35,  # 粗糙度
                metallic=0.0,  # 金属度
                ior=1.47,  # 折射率
            ),
        )

        self.mug = self.scene.add_entity(  # 添加杯子实体
            morph=gs.morphs.MJCF(file=str(mug_path)),  # 用 MJCF 描述杯子
            material=gs.materials.Rigid(),  # 刚体材质
        )

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子


        rack_box = self.world_aabb.half("y", "high")  # 取工作空间 y 高半区作为碗架采样盒
        mug_box = self.world_aabb.half("y", "low")  # 取工作空间 y 低半区作为杯子采样盒
        rack_pos = sample_in_aabb_center_xyz_band(  # 采样碗架位置
            rack_box,  # 碗架采样盒
            band_xyz=(RACK_XY_BAND, RACK_XY_BAND, 0.0),  # x/y 带宽
            range_z=(RACK_Z, RACK_Z),  # z 固定高度
            env_idx=envs_idx,  # 环境索引
        )

        mug_pos = sample_in_aabb_center_xyz_band(  # 采样杯子位置
            mug_box,  # 杯子采样盒
            band_xyz=(MUG_XY_BAND, MUG_XY_BAND, 0.0),  # x/y 带宽
            range_z=(MUG_Z, MUG_Z),  # z 固定高度
            env_idx=envs_idx,  # 环境索引
        )

        self.rack.set_pos(rack_pos, envs_idx=envs_idx)  # 设置碗架位置
        self.mug.set_pos(mug_pos, envs_idx=envs_idx)  # 设置杯子位置

        yaw_half_range_rad = math.radians(YAW_DEG)  # 偏航半范围转弧度
        yaw_randomizer = YawRandomizer(  # 创建偏航随机器
            yaw_range=(-yaw_half_range_rad, yaw_half_range_rad),  # 偏航范围
        )
        rack_quat = yaw_randomizer.quat(env_idx=envs_idx)  # 生成碗架随机姿态
        mug_quat = yaw_randomizer.quat(env_idx=envs_idx)  # 生成杯子随机姿态
        self.rack.set_quat(rack_quat, envs_idx=envs_idx, relative=True)  # 相对设置碗架姿态
        self.mug.set_quat(mug_quat, envs_idx=envs_idx, relative=True)  # 相对设置杯子姿态

    def _get_extra_obs(self) -> dict[str, Any]:  # 额外观测钩子
        rack_aabb = self.rack.get_AABB()  # 获取碗架的 AABB
        if rack_aabb.ndim == 2:  # 单环境（二维）
            rack_aabb_min, rack_aabb_max = rack_aabb[0], rack_aabb[1]  # 直接解包下界与上界
            rack_top_z = rack_aabb_max[2:3]  # 取顶面 z（保持 (1,) 避免标量）
        else:  # 多环境（三维）
            rack_aabb_min, rack_aabb_max = rack_aabb[:, 0, :], rack_aabb[:, 1, :]  # 按批次解包下界与上界
            rack_top_z = rack_aabb_max[..., 2]  # 取顶面 z

        return {  # 返回额外观测字典
            "rack_pos": self.rack.get_pos(),  # 碗架位置
            "rack_quat": self.rack.get_quat(),  # 碗架姿态
            "rack_aabb_lo": rack_aabb_min,  # 碗架包围盒下界
            "rack_aabb_hi": rack_aabb_max,  # 碗架包围盒上界
            "rack_inner_lo": rack_aabb_min[..., :2] + XY_MARGIN,  # 碗架内区域下界
            "rack_inner_hi": rack_aabb_max[..., :2] - XY_MARGIN,  # 碗架内区域上界
            "rack_top_z": rack_top_z,  # 碗架顶面高度
            "mug_pos": self.mug.get_pos(),  # 杯子位置
            "mug_quat": self.mug.get_quat(),  # 杯子姿态
            "mug_vel": self.mug.get_vel(),  # 杯子线速度
            "mug_ang": self.mug.get_ang(),  # 杯子角速度
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        """Return True when the mug has rested in the rack for REST_FRAMES steps."""
        # 方法文档字符串：杯子在碗架内静置 REST_FRAMES 步即返回 True
        other = obs["state"]["other"]  # 取额外观测
        mug_pos = other["mug_pos"].reshape(-1, 3)  # 杯子位置整形
        tcp = obs["state"]["gripper"]["tcp_pos"].reshape(-1, 3)  # 工具中心点位置整形

        inner_lo = other["rack_inner_lo"].reshape(-1, 2)  # 碗架内区域下界整形
        inner_hi = other["rack_inner_hi"].reshape(-1, 2)  # 碗架内区域上界整形
        rack_lo = other["rack_aabb_lo"].reshape(-1, 3)  # 碗架包围盒下界整形
        rack_hi = other["rack_aabb_hi"].reshape(-1, 3)  # 碗架包围盒上界整形
        rack_top_z = other["rack_top_z"].reshape(-1)  # 碗架顶面高度整形

        inside_xy = (  # 杯子水平位置是否在碗架内
            (mug_pos[:, 0] >= inner_lo[:, 0])  # x 不低于下界
            & (mug_pos[:, 0] <= inner_hi[:, 0])  # x 不高于上界
            & (mug_pos[:, 1] >= inner_lo[:, 1])  # y 不低于下界
            & (mug_pos[:, 1] <= inner_hi[:, 1])  # y 不高于上界
        )
        z_ok = (rack_top_z  - mug_pos[:, 2]  >= Z_TOL) & (mug_pos[:,2] > 0)  # 杯子低于架口且高于桌面
        tcp_inside_rack = (  # 工具中心点是否在碗架包围盒内
            (tcp[:, 0] >= rack_lo[:, 0])  # x 不低于下界
            & (tcp[:, 0] <= rack_hi[:, 0])  # x 不高于上界
            & (tcp[:, 1] >= rack_lo[:, 1])  # y 不低于下界
            & (tcp[:, 1] <= rack_hi[:, 1])  # y 不高于上界
            & (tcp[:, 2] >= rack_lo[:, 2])  # z 不低于下界
            & (tcp[:, 2] <= rack_hi[:, 2])  # z 不高于上界
        )
        tcp_clear = ~tcp_inside_rack  # 工具中心点不在碗架内（已松手撤出）


        return tcp_clear & inside_xy & z_ok  # 全部条件满足即成功
