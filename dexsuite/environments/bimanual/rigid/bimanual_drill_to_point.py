"""Bimanual drill-to-point rigid environment.

The robot must align a power-drill tip with a target marker on a wooden wall.
"""
# 模块文档字符串：双臂电钻对准点刚体环境；机器人需将电钻钻头对准木墙上的目标标记

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 数学函数库（角度/弧度换算等）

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
HORIZON = 30000  # 回合最大步数

# Task  # 任务参数
DRILL_MARGIN = 0.03  # 电钻对准容差（米）

CUBE_SIZE = 0.05  # 立方体尺寸（米）
DRILL_BASE_QUAT = (0.0, 0.0, 0.7071068, 0.7071068)  # 电钻基准姿态四元数
ZERO_POS = (0.0, 0.0, 0.0)  # 零点位置

# Wall  # 墙面参数
WALL_BASE_POS = (1.05, 0.35, 0.35)  # 墙面基准位置
WALL_EULER_DEG = (0.0, 0.0, 80.0)  # 墙面欧拉角（度）
WALL_SCALE = 0.5  # 墙面缩放

WALL_BAND_XYZ = (0.05, 0.0, 0.05)  # 墙面位置采样的 XYZ 带宽
SLOPE_TILT = -35.0  # 墙面采样倾斜坡度（度）

# Child offsets (in local frames at link time)  # 子实体局部偏移（链接时局部坐标系下）
DRILL_TIP_LOCAL = (-0.12, 0.055, 0.00)  # 钻头尖端局部位置
TARGET_LOCAL_POS = (-0.02, 0.005, 0.00)  # 目标标记局部位置
TARGET_EULER_DEG = (9.0, 90.0, 0.0)  # 目标标记欧拉角（度）

# Sampling / randomization  # 采样/随机化
DRILL_YAW_DEG = 10.0  # 电钻偏航角范围（+/- 度）

# Success / failure  # 成功/失败判据
TIP_TARGET_DIST_THR = 0.03  # 钻尖到目标距离阈值（3 厘米）
ROLL_TARGET_RAD = 1.5707963  # 目标横滚角（约绕 X 轴 -90 度）
ROLL_TOL_RAD = math.radians(30.0)  # 横滚角容差（+/- 30 度）
DROP_VZ_THR = -0.80  # 掉落判据：Z 向速度阈值（米/秒，快速下落）
DROP_TCP_DIST = 0.20  # 掉落判据：TCP 距离阈值（米，TCP 远离）
DROP_GRACE = 4  # 掉落判据宽限帧数


@register_env("bimanual_drill_to_point")  # 注册环境名为 bimanual_drill_to_point
class BimanualDrillToPointEnv(BaseEnv):  # 双臂电钻对准点环境类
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
        self._drops = 0  # 初始化掉落计数

    # ------------------- scene --------------------------------------- #  # 场景搭建分节
    def _setup_scene(self) -> None:  # 场景搭建钩子
        drill_path = get_object_path("tools/power_drill")  # 获取电钻资源路径
        wood_block = get_object_path("tools/wood_block/wood_block_fixed.xml")  # 获取木墙资源路径

        self.robot_offset_box = self.world_aabb.half("x", "low")  # 取工作空间 X 轴下半区作为机器人偏移包围盒

        self.wood_box = self.world_aabb.half("y", "high").half("y", "high")  # 取 Y 轴上半区再取上半区作为木墙采样盒
        self.wood_box.min[0] = self.robot_offset_box.max[0]  # 木墙盒 X 下界设为机器人盒 X 上界

        self.drill_box = self.world_aabb.half("y", "low").half("y", "low")  # 取 Y 轴下半区再取下半区作为电钻采样盒
        self.drill_box.min[0] = self.robot_offset_box.max[0]  # 电钻盒 X 下界设为机器人盒 X 上界
        drill_spawn_center_xyz = self.drill_box.center()  # 取电钻盒中心作为出生中心
        drill_spawn_pos_list = drill_spawn_center_xyz.tolist()  # 转为 Python 列表
        drill_spawn_pos_list[2] = 0.1  # 将 Z 坐标设为 0.1 米
        self.drill_spawn_pos = tuple(drill_spawn_pos_list)  # 存为元组作为电钻出生位置
        self.drill_yaw_half_range_rad = math.radians(DRILL_YAW_DEG)  # 偏航角半范围（弧度）

        # Drill parent (spawned at base pose)  # 电钻父实体（以基准姿态出生）
        self.drill = self.scene.add_entity(  # 添加电钻实体
            gs.morphs.MJCF(  # 使用 MJCF 形态
                file=str(drill_path),  # 资源文件路径
                quat=DRILL_BASE_QUAT,  # 初始四元数
                collision=True,  # 开启碰撞
                pos=self.drill_spawn_pos,  # 出生位置
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )
        # Drill tip (child) - place near the chuck; simple local offset at link time  # 钻头尖端（子实体）：置于夹头附近，链接时用简单局部偏移
        self.drill_tip = self.scene.add_entity(  # 添加钻头尖端实体
            gs.morphs.Sphere(  # 使用球体形态
                radius=0.01,  # 半径 0.01 米
                collision=False,  # 不参与碰撞
                fixed=True,  # 固定
                pos=DRILL_TIP_LOCAL,  # 局部位置
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.2, 0.8, 0.2)),  # 绿色表面
        )
        link_entities(  # 将钻尖链接到电钻
            parent_entity=self.drill,  # 父实体为电钻
            child_entity=self.drill_tip,  # 子实体为钻尖
            parent_link_name=self.drill.links[0].name,  # 父链接名
            child_link_name=self.drill_tip.links[0].name,  # 子链接名
        )
        # Wooden wall (parent)  # 木墙（父实体）
        self.wooden_wall = self.scene.add_entity(  # 添加木墙实体
            gs.morphs.MJCF(  # 使用 MJCF 形态
                file=str(wood_block),  # 资源文件路径
                pos=WALL_BASE_POS,  # 基准位置
                euler=WALL_EULER_DEG,  # 欧拉角
                scale=WALL_SCALE,  # 缩放
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )
        # Target (child of wall)  # 目标标记（墙的子实体）
        self.target = self.scene.add_entity(  # 添加目标标记实体
            gs.morphs.Cylinder(  # 使用圆柱体形态
                height=0.01,  # 高度 0.01 米
                radius=0.005,  # 半径 0.005 米
                pos=TARGET_LOCAL_POS,  # 局部位置
                euler=TARGET_EULER_DEG,  # 欧拉角
                fixed=True,  # 固定
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.2, 0.8, 0.2)),  # 绿色表面
        )
        link_entities(  # 将目标标记链接到木墙
            parent_entity=self.wooden_wall,  # 父实体为木墙
            child_entity=self.target,  # 子实体为目标标记
            parent_link_name=self.wooden_wall.links[0].name,  # 父链接名
            child_link_name=self.target.links[0].name,  # 子链接名
        )

    # ------------------- reset --------------------------------------- #  # 复位分节
    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子
        self._drops = 0  # 清零掉落计数
        # Randomize drill yaw around base orientation (absolute, world-frame)  # 围绕基准姿态随机化电钻偏航（绝对、世界坐标系）

        drill_yaw_randomizer = YawRandomizer(  # 创建偏航随机化器
            yaw_range=(-self.drill_yaw_half_range_rad, self.drill_yaw_half_range_rad),  # 偏航范围（+/- 半范围）
        )
        yaw_rand_quat = drill_yaw_randomizer.quat(  # 生成随机偏航四元数
            base_quat=DRILL_BASE_QUAT,  # 基准四元数
            frame="world",  # 世界坐标系
            env_idx=envs_idx,  # 环境索引
        )
        self.drill.set_quat(yaw_rand_quat, envs_idx=envs_idx)  # 设置电钻四元数

        # Sample wall position around a line y = a*x + b  # 沿直线 y = a*x + b 采样墙面位置

        # line parameters  # 直线参数
        slope_tilt_rad = math.radians(SLOPE_TILT)  # 绕 Z 轴的倾斜角（弧度）
        wall_slope = float(math.tan(slope_tilt_rad))  # 直线斜率
        wall_intercept = float(WALL_BASE_POS[1]) - wall_slope * float(WALL_BASE_POS[0])  # 直线 y 截距

        raw_sample = sample_in_aabb_center_xyz_band(  # 在木墙盒内采样位置
            self.wood_box,  # 采样盒
            band_xyz=WALL_BAND_XYZ,  # XYZ 带宽
            range_z=(0.48, 0.58),  # Z 范围
            env_idx=envs_idx,  # 环境索引
        )
        is_single_env_sample = raw_sample.ndim == 1  # 判断是否为单环境样本（一维）
        wall_positions = raw_sample.reshape(-1, 3).to(  # 重塑为 (N,3) 并转到设备
            device=self.device,  # 目标设备
            dtype=torch.float32,  # 浮点 32 位
        )

        wall_x = wall_positions[:, 0]  # 提取墙位置 X 分量
        wall_y_on_line = wall_slope * wall_x + float(wall_intercept)  # 按直线计算 Y 分量

        wall_y = wall_y_on_line.clamp(  # 将 Y 分量裁剪到盒内范围
            float(self.wood_box.min[1]),  # Y 下界
            float(self.wood_box.max[1]),  # Y 上界
        )

        wall_z = wall_positions[:, 2]  # 提取墙位置 Z 分量

        clamped_wall_positions = torch.stack([wall_x, wall_y, wall_z], dim=1)  # 拼接回 (N,3) 位置
        clamped_wall_positions = self.wood_box.clamp(clamped_wall_positions)  # 将整体位置裁剪到盒内
        wall_positions_to_set = (  # 决定最终要设置的位置
            clamped_wall_positions.squeeze(0)  # 单环境时去掉第一维
            if is_single_env_sample  # 若为单环境样本
            else clamped_wall_positions  # 否则保留批维
        )

        self.wooden_wall.set_pos(wall_positions_to_set, envs_idx=envs_idx)  # 设置木墙位置
        # Children (target) follow automatically because of the link.  # 子实体（目标）因链接关系自动跟随

    def _compute_reward(self, obs) -> torch.Tensor:  # 奖励计算钩子（本任务奖励由外部驱动，此处返回零）
        return torch.zeros(self.n_envs, dtype=torch.float32, device=self.device)  # 返回全零奖励
