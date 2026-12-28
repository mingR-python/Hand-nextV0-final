"""Bimanual make-coffee rigid environment.

The robot must place a mug onto the tray region of a fixed coffee machine. The
target marker is attached to the machine to represent the tray goal pose.
"""
# 模块文档字符串：双臂冲咖啡刚体环境；机器人需将杯子放到固定咖啡机的托盘区域，目标标记附着于机器表示托盘目标位姿

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 数学函数库（角度/弧度换算）
from typing import Any  # 任意类型占位符

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资源文件路径
from dexsuite.utils.randomizers import (  # 随机采样工具
    YawRandomizer,  # 偏航角随机化器
    sample_in_aabb_center_xyz_band,  # 在 AABB 内按 XYZ 带宽采样中心点
)
from dexsuite.utils.robot_utils import link_entities  # 将子实体链接到父实体

# Simulation  # 仿真参数
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 每步子步数
HORIZON = 1000  # 回合最大步数

# Scene  # 场景参数
MACHINE_SCALE = 0.25  # 咖啡机缩放
MUG_SCALE = 1  # 杯子缩放

# Tray region (acceptance zone in the machine frame)  # 托盘区域（机器坐标系下的接受区）
TRAY_OFF_X = 0.00  # 机器系 X 偏移（机器朝向 +Y 时 +X 指向机器人）
TRAY_OFF_Y = -0.1  # 机器系 Y 偏移（机器在 +Y 侧时 -Y 指向机器人）
TRAY_HALF_SX = 0.06  # 机器系 X 半宽（接受区约 12 厘米）
TRAY_HALF_SY = 0.06  # 机器系 Y 半宽
Z_TOL = 0.14  # 相对机器底部的 Z 带宽（杯子质心须在带内）

# Success / failure  # 成功/失败阈值
TCP_CLEARANCE = 0.1  # TCP 须距杯子包围盒至少 10 厘米
REST_FRAMES = 5  # 静置判定帧数
REST_LIN_V_MAX, REST_ANG_V_MAX = 0.05, 0.50  # 静置线/角速度阈值（米/秒，弧度/秒）
DROP_VZ_THR = -0.60  # 掉落判据：Z 向速度阈值
DROP_TCP_DIST = 0.20  # 掉落判据：TCP 距离阈值
DROP_GRACE = 3  # 掉落判据宽限帧数
DROP_TCP_DIST_THR = DROP_TCP_DIST  # 掉落 TCP 距离阈值（复用 DROP_TCP_DIST）

# Sampling / randomization  # 采样/随机化参数
MACHINE_Z = 0.1275  # 机器 Z 坐标
MUG_Z_OFFSET = 0.05  # 杯子 Z 偏移
MACHINE_XY_BAND = 0.1  # 机器 XY 采样带宽（米）
MACHINE_OFFSET_X = 0.5  # 机器 X 偏移
MACHINE_OFFSET_Y = 0.2  # 机器 Y 偏移

MUG_XY_BAND = 0.17  # 杯子 XY 采样带宽（米）
YAW_DEG = 45.0  # 随机旋转角度（度）
GAP_MARGIN = 0.05  # 桌面两半之间间隙（米）
ROBOT_BASE_RADIUS = 0.5  # 机器人基座半径
MACHINE_CORNER_STRIP = 0.07  # 机器 +X/+Y 角落附近的条带宽度（米）
MACHINE_PUSH_XY = 0.03  # 采样后向 +X/+Y 的额外偏移

# Misc  # 杂项
ZERO_POSITION = (0, 0, 0)  # 零点位置
MUG_TARGET_LOCAL = (-0.175, 0.0, -0.05)  # 杯子目标点局部位置


@register_env("bimanual_make_coffee")  # 注册环境名为 bimanual_make_coffee
class BimanualMakeCoffeeEnv(BaseEnv):  # 双臂冲咖啡环境类
    """Place a mug on the tray of a coffee machine."""
    # 类文档字符串：将杯子放到咖啡机的托盘上

    allowed_modes = ("single",)  # 允许的模式：仅单臂

    def __init__(  # 构造函数
        self,
        *,
        robot,  # 机器人配置
        cameras,  # 相机配置
        sim,  # 仿真配置
        render_mode: str | None,  # 渲染模式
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
        # Runtime gates / caches  # 运行时门控/缓存
        self._resting: int = 0  # 静置计数
        self._drops: int = 0  # 掉落计数

        # Cached machine AABB and derived tray region  # 缓存的机器包围盒及派生的托盘区域
        self._mach_lo: torch.Tensor | None = None  # 机器包围盒下界（形状 (3,)）
        self._mach_hi: torch.Tensor | None = None  # 机器包围盒上界（形状 (3,)）
        self._mach_bottom_z: float | None = None  # 机器底面 Z
        self._tray_lo: torch.Tensor | None = None  # 托盘下界（仅 xy，形状 (2,)）
        self._tray_hi: torch.Tensor | None = None  # 托盘上界（仅 xy，形状 (2,)）

        # Last-step booleans for debug printing  # 上一步布尔量用于调试打印
        self._last_success: dict[str, bool] = {}  # 上一步成功标志字典
        self._last_failure: dict[str, bool] = {}  # 上一步失败标志字典

    # Scene --------------------------------------------------------------  # 场景分节
    def _setup_scene(self) -> None:  # 场景搭建钩子
        machine_path = get_object_path("partnet/nespresso_machine")  # 获取咖啡机资源路径
        mug_path = get_object_path("kitchen/mug")  # 获取杯子资源路径

        # Coffee machine body  # 咖啡机机身
        self.machine = self.scene.add_entity(  # 添加咖啡机实体
            morph=gs.morphs.URDF(  # 使用 URDF 形态
                file=str(machine_path),  # 资源文件路径
                scale=MACHINE_SCALE,  # 缩放
                pos=ZERO_POSITION,  # 位置
                euler=(0.0, 0.0, 0.0),  # 欧拉角
                fixed=True,  # 固定
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        # Mug to place on the tray  # 待放置到托盘上的杯子
        self.mug = self.scene.add_entity(  # 添加杯子实体
            morph=gs.morphs.MJCF(  # 使用 MJCF 形态
                file=str(mug_path),  # 资源文件路径
                scale=MUG_SCALE,  # 缩放
                pos=ZERO_POSITION,  # 位置
                euler=(0.0, 0.0, 0.0),  # 欧拉角
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        # Target point on the machine tray, matching single-arm make_coffee.  # 机器托盘上的目标点，与单臂 make_coffee 一致
        self.mug_target = self.scene.add_entity(  # 添加杯子目标点实体
            morph=gs.morphs.Sphere(  # 使用球体形态
                radius=0.01,  # 半径 0.01 米
                collision=False,  # 不参与碰撞
                fixed=True,  # 固定
                pos=MUG_TARGET_LOCAL,  # 局部位置
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(255, 0.0, 0.0)),  # 红色表面
        )
        link_entities(  # 将杯子目标点链接到咖啡机
            parent_entity=self.machine,  # 父实体为咖啡机
            child_entity=self.mug_target,  # 子实体为目标点
            parent_link_name=self.machine.links[0].name,  # 父链接名
            child_link_name=self.mug_target.links[0].name,  # 子链接名
        )

        self.machine_box = self.world_aabb.half("y", "high")  # 取工作空间 Y 轴上半区作为机器采样盒
        self.mug_box = self.world_aabb.half("y", "low").half("y", "low")  # 取 Y 轴下半区再取下半区作为杯子采样盒

        # away from the robot arm  # 远离机械臂一侧
        self.objects_side_x = self.world_aabb.half("x", "high")  # 取 X 轴上半区作为物体侧盒

        self.mug_box.min[0] = self.objects_side_x.min[0]  # 杯子盒 X 下界设为物体侧盒下界
        self.machine_box.min[0] = self.objects_side_x.min[0] + MACHINE_OFFSET_X  # 机器盒 X 下界加偏移
        self.machine_box.min[1] += MACHINE_OFFSET_Y  # 机器盒 Y 下界加偏移

    # Reset --------------------------------------------------------------  # 复位分节
    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子
        self._resting = 0  # 清零静置计数
        self._drops = 0  # 清零掉落计数

        # -----------------------------------------------------------------  # 分隔注释
        mug_pos = sample_in_aabb_center_xyz_band(  # 采样杯子位置
            self.mug_box,  # 杯子采样盒
            band_xyz=(MUG_XY_BAND, MUG_XY_BAND, 0),  # XY 带宽，Z 无带宽
            range_z=(MUG_Z_OFFSET, MUG_Z_OFFSET),  # Z 固定为偏移量
            env_idx=envs_idx,  # 环境索引
        )

        machine_pos = sample_in_aabb_center_xyz_band(  # 采样机器位置
            self.machine_box,  # 机器采样盒
            range_x=(  # X 范围限制在角落条带
                float(self.machine_box.max[0]) - MACHINE_CORNER_STRIP,  # X 下界
                float(self.machine_box.max[0]),  # X 上界
            ),
            range_y=(  # Y 范围限制在角落条带
                float(self.machine_box.max[1])  # Y 上界减偏移再减条带
                - MACHINE_OFFSET_Y
                - MACHINE_CORNER_STRIP,
                float(self.machine_box.max[1]) - MACHINE_OFFSET_Y,  # Y 上界
            ),
            range_z=(MACHINE_Z, MACHINE_Z),  # Z 固定
            env_idx=envs_idx,  # 环境索引
        )
        machine_pos = machine_pos.reshape(-1, 3)  # 重塑为 (N,3)
        machine_pos[:, 0] += MACHINE_PUSH_XY  # X 方向额外偏移
        machine_pos[:, 1] += MACHINE_PUSH_XY  # Y 方向额外偏移
        machine_pos = self.machine_box.clamp(machine_pos)  # 裁剪到机器盒内
        if machine_pos.shape[0] == 1 and envs_idx is None:  # 若单样本且未指定索引
            machine_pos = machine_pos.squeeze(0)  # 去掉批维

        # -----------------------------------------------------------------  # 分隔注释


        # Apply random yaws  # 应用随机偏航
        yaw_limit_rad = math.radians(YAW_DEG)  # 偏航角上限（弧度）

        # make it more prone to face the robot  # 使机器更倾向于面向机器人
        yaw_randomizer = YawRandomizer(  # 创建偏航随机化器
            yaw_range=(yaw_limit_rad / 3, yaw_limit_rad),  # 偏航范围（三分之一到全范围）
        )

        self.machine.set_pos(machine_pos, envs_idx=envs_idx)  # 设置机器位置

        self.machine.set_quat(  # 设置机器四元数
            yaw_randomizer.quat(env_idx=envs_idx),  # 随机偏航四元数
            envs_idx=envs_idx,  # 环境索引
        )

        self.mug.set_pos(mug_pos, envs_idx=envs_idx)  # 设置杯子位置
        self.mug.set_quat(yaw_randomizer.quat(env_idx=envs_idx), envs_idx=envs_idx)  # 设置杯子随机偏航

        # Save machine AABB and compute tray rectangle  # 保存机器包围盒并计算托盘矩形
        machine_aabb = self.machine.get_AABB().to(self.device)  # 获取机器包围盒并转到设备（形状 (2,3)）
        self._mach_lo = machine_aabb[0]  # 机器包围盒下界
        self._mach_hi = machine_aabb[1]  # 机器包围盒上界
        self._mach_bottom_z = float(self._mach_lo[2].item())  # 机器底面 Z

        machine_center_x = float((self._mach_lo[0] + self._mach_hi[0]) * 0.5)  # 机器中心 X
        machine_center_y = float((self._mach_lo[1] + self._mach_hi[1]) * 0.5)  # 机器中心 Y

        # Calculate the tray's target center, offset from the machine's center  # 由机器中心偏移计算托盘目标中心
        # The tray is where we need to place the mug  # 托盘即杯子目标放置处
        tray_center_x = machine_center_x + TRAY_OFF_X  # 托盘中心 X
        tray_center_y = machine_center_y + TRAY_OFF_Y  # 托盘中心 Y

        # Calculate the min/max bounds of the tray acceptance region  # 计算托盘接受区边界
        tray_min_x = tray_center_x - TRAY_HALF_SX  # 托盘 X 下界
        tray_max_x = tray_center_x + TRAY_HALF_SX  # 托盘 X 上界
        tray_min_y = tray_center_y - TRAY_HALF_SY  # 托盘 Y 下界
        tray_max_y = tray_center_y + TRAY_HALF_SY  # 托盘 Y 上界

        self._tray_min = (tray_min_x, tray_min_y)  # 保存托盘下界 (x, y)
        self.tray_max = (tray_max_x, tray_max_y)  # 保存托盘上界 (x, y)

    # Observations -------------------------------------------------------  # 观测分节
    def _get_extra_obs(self) -> dict[str, Any]:  # 额外观测钩子
        return {  # 返回额外观测字典
            "machine_pos": self.machine.get_pos(),  # 机器位置
            "machine_quat": self.machine.get_quat(),  # 机器四元数
            "mug_pos": self.mug.get_pos(),  # 杯子位置
            "mug_quat": self.mug.get_quat(),  # 杯子四元数
            "mug_target_pos": self.mug_target.get_pos(),  # 目标点位置
            "mug_target_quat": self.mug_target.get_quat(),  # 目标点四元数
        }
