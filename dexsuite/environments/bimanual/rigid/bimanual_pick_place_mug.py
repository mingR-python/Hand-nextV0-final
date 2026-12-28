"""Bimanual mug pick-and-place rigid environment.

The robot must place a mug into a dish rack and leave it resting inside the
rack region.
"""
# 模块文档字符串：双臂杯子抓放刚体环境；机器人需将杯子放入沥水架并静置于架内区域

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 数学函数库（角度/弧度换算）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资源文件路径
from dexsuite.utils.randomizers import (  # 随机采样工具
    YawRandomizer,  # 偏航角随机化器
    sample_in_aabb_center_xy_band,  # 在 AABB 内按 XY 带宽采样中心点
)

# Simulation  # 仿真参数
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 2  # 每步子步数
HORIZON = 40_000  # 回合最大步数

# Success thresholds  # 成功阈值
XY_MARGIN = 0.04  # XY 放置容差（米）
Z_TOL = 0.14  # Z 方向容差（米）

# Assets  # 资源路径
RACK_PATH = "kitchen/dish_rack"  # 沥水架资源路径
MUG_PATH = "kitchen/mug"  # 杯子资源路径

# Resting checks  # 静置判定
REST_FRAMES = 5  # 静置判定帧数
REST_VEL_THR = 0.05  # 静置线速度阈值（米/秒）
REST_ANG_THR = 0.50  # 静置角速度阈值（弧度/秒）

# Failure (drop) checks  # 失败（掉落）判定
DROP_VZ_THR = -0.60  # 掉落判据：Z 向速度阈值
DROP_TCP_DIST_THR = 0.20  # 掉落判据：TCP 距离阈值
DROP_GRACE_FRAMES = 3  # 掉落判据宽限帧数

# Sampling  # 采样参数
WS_MARGIN = (0.02, 0.02, 0.00)  # 工作空间边距（xyz）
RACK_Z = 0.085  # 沥水架 Z 坐标
MUG_Z = 0.05  # 杯子 Z 坐标
RACK_XY_BAND = 0.12  # 沥水架 XY 采样带宽
MUG_XY_BAND = 0.12  # 杯子 XY 采样带宽
YAW_DEG = 10.0  # 偏航角度范围（度）


@register_env("bimanual_pick_place_mug")  # 注册环境名为 bimanual_pick_place_mug
class BimanualPickPlaceMugEnv(BaseEnv):  # 双臂杯子抓放环境类
    """Pick a mug and place it into a dish rack."""
    # 类文档字符串：抓起杯子并放入沥水架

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
        """Initialize the PickPlaceMugEnv environment."""
        # 方法文档字符串：初始化 PickPlaceMugEnv 环境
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
        rack_path = get_object_path(RACK_PATH)  # 获取沥水架资源路径
        mug_path = get_object_path(MUG_PATH)  # 获取杯子资源路径

        self.rack = self.scene.add_entity(  # 添加沥水架实体
            morph=gs.morphs.MJCF(  # 使用 MJCF 形态
                file=str(rack_path),  # 资源文件路径
                batch_fixed_verts=True,  # 批复位时该固定模型使用每环境位姿
                scale=0.8,  # 缩放
                euler=(90.0, 0.0, 0.0),  # 欧拉角
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Plastic(  # 塑料表面
                color=(0.95, 0.95, 0.95),  # 白色
                roughness=0.35,  # 粗糙度
                metallic=0.0,  # 非金属
                ior=1.47,  # 折射率
            ),
        )

        self.mug = self.scene.add_entity(  # 添加杯子实体
            morph=gs.morphs.MJCF(file=str(mug_path)),  # 使用 MJCF 形态
            material=gs.materials.Rigid(),  # 刚体材质
        )

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子
        rack_box = self._workspace_aabbs["left"].half("x", "high")  # 取左臂工作空间 X 轴上半区作为沥水架采样盒
        mug_box = self._workspace_aabbs["right"].half("x", "high")  # 取右臂工作空间 X 轴上半区作为杯子采样盒

        rack_pos = sample_in_aabb_center_xy_band(  # 采样沥水架位置
            rack_box,  # 沥水架采样盒
            band_xy=(RACK_XY_BAND, RACK_XY_BAND, 0.0),  # XY 带宽
            z=RACK_Z,  # Z 固定
            env_idx=envs_idx,  # 环境索引
        )

        mug_pos = sample_in_aabb_center_xy_band(  # 采样杯子位置
            mug_box,  # 杯子采样盒
            band_xy=(MUG_XY_BAND, MUG_XY_BAND, 0.0),  # XY 带宽
            z=MUG_Z,  # Z 固定
            env_idx=envs_idx,  # 环境索引
        )

        self.rack.set_pos(pos=rack_pos, envs_idx=envs_idx)  # 设置沥水架位置
        self.mug.set_pos(pos=mug_pos, envs_idx=envs_idx)  # 设置杯子位置

        yaw_half_range_rad = math.radians(YAW_DEG)  # 偏航半范围（弧度）
        yaw_randomizer = YawRandomizer(  # 创建偏航随机化器
            yaw_range=(-yaw_half_range_rad, yaw_half_range_rad),  # 偏航范围（+/- 半范围）
        )
        rack_quat = yaw_randomizer.quat(env_idx=envs_idx)  # 沥水架随机偏航四元数
        mug_quat = yaw_randomizer.quat(env_idx=envs_idx)  # 杯子随机偏航四元数

        self.rack.set_quat(rack_quat, envs_idx=envs_idx, relative=True)  # 相对设置沥水架四元数
        self.mug.set_quat(mug_quat, envs_idx=envs_idx, relative=True)  # 相对设置杯子四元数

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测钩子
        return {  # 返回额外观测字典
            "rack_pos": self.rack.get_pos(),  # 沥水架位置
            "rack_quat": self.rack.get_quat(),  # 沥水架四元数
            "mug_pos": self.mug.get_pos(),  # 杯子位置
            "mug_quat": self.mug.get_quat(),  # 杯子四元数
            "mug_linear_vel": self.mug.get_vel(),  # 杯子线速度
            "mug_angular_vel": self.mug.get_ang(),  # 杯子角速度
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        mug_pos = obs["state"]["other"]["mug_pos"]  # 读取杯子位置
        rack_pos = obs["state"]["other"]["rack_pos"]  # 读取沥水架位置

        mug_xy = mug_pos[..., :2]  # 杯子 XY 分量
        rack_xy = rack_pos[..., :2]  # 沥水架 XY 分量

        xy_ok = torch.all(  # 判断杯子 XY 是否在架中心附近
            torch.abs(mug_xy - rack_xy) <= 0.1,  # 两方向差都不超过 0.1 米
            dim=-1,  # 沿最后一维判断
        )

        # 2 - Mug COM Z is within +/- 0.14 m of the rack top Z (no explicit contact check).  # 判据 2：杯子质心 Z 距架顶 Z 在 ±0.14 米内（无显式接触检测）
        mug_z = mug_pos[..., 2]  # 杯子 Z 分量
        rack_top_z = rack_pos[..., 2]  # 沥水架顶 Z
        z_ok = torch.abs(mug_z - rack_top_z) <= Z_TOL  # 判断 Z 差是否在容差内

        # 3 - Mug is "resting": low linear and angular speeds.  # 判据 3：杯子静置，线/角速度都很低
        mug_linear_vel = obs["state"]["other"]["mug_linear_vel"]  # 杯子线速度
        mug_angular_vel = obs["state"]["other"]["mug_angular_vel"]  # 杯子角速度
        vel_ok = torch.norm(mug_linear_vel, dim=-1) <= REST_VEL_THR  # 线速度范数低于阈值
        ang_ok = torch.norm(mug_angular_vel, dim=-1) <= REST_ANG_THR  # 角速度范数低于阈值

        return xy_ok & z_ok & vel_ok & ang_ok  # 所有条件同时满足才算成功
