"""Bimanual pan pick-and-place rigid environment.

The robot must move a frying pan from a burner on the hot plate onto a kitchen
mat.
"""
# 模块文档字符串：双臂平底锅抓放刚体环境；机器人需将煎锅从灶台炉头移到厨房垫上

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 数学函数库（角度/弧度换算）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资源文件路径
from dexsuite.utils.randomizers import (  # 随机采样工具
    YawRandomizer,  # 偏航角随机化器
    sample_around_point_xy,  # 围绕锚点 XY 采样
    sample_index,  # 随机采样索引
)
from dexsuite.utils.robot_utils import link_entities  # 将子实体链接到父实体

# Simulation  # 仿真参数
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 每步子步数
HORIZON = 700  # 回合最大步数

# Success / failure thresholds  # 成功/失败阈值
XY_MARGIN = 0.04  # XY 放置容差（米）
Z_TOL = 0.02  # Z 方向容差（米）
TCP_CLEARANCE = 0.08  # TCP 远离判据距离（米）
REST_FRAMES = 5  # 静置判定帧数
REST_LIN_V_MAX = 0.05  # 静置线速度阈值（米/秒）
REST_ANG_V_MAX = 0.50  # 静置角速度阈值（弧度/秒）
DROP_VZ_THR = -0.60  # 掉落判据：Z 向速度阈值
DROP_TCP_DIST = 0.20  # 掉落判据：TCP 距离阈值
DROP_GRACE = 3  # 掉落判据宽限帧数

# Scene  # 场景参数
HOT_PLATE_SCALE = 2  # 灶台缩放
KITCHEN_MAT_SCALE = 0.8  # 厨房垫缩放

# Base poses  # 基准位姿
HOT_PLATE_Z = -0.01  # 灶台 Z 坐标
MAT_Z = -0.005  # 厨房垫 Z 坐标
PAN_Z_OFFSET = 0.01  # 平底锅相对灶台的 Z 偏移

HOT_PLATE_BASE = (0.65, -0.10, -0.01)  # 灶台基准位置
MAT_BASE = (HOT_PLATE_BASE[0], HOT_PLATE_BASE[1] + 0.55, -0.005)  # 厨房垫基准位置（灶台 Y 方向 +0.55）

# Sampling  # 采样参数
BURNERS_POSITIONS = [(-0.07, 0.14), (-0.10, -0.17), (0.14, 0.17), (0.12, -0.15)]  # 四个炉头相对灶台的位置
BURNER_INDICES = range(len(BURNERS_POSITIONS))  # 炉头索引序列
BURNERS_TENSOR = torch.tensor(BURNERS_POSITIONS, dtype=torch.float32)  # 炉头位置张量

PAN_HOTPLATE_SAMPLING = (0.03, 0.03)  # 平底锅在灶台上的采样带宽
YAW_DEG = 20.0  # 偏航角度范围（度）

GAP_MARGIN = 0.05  # 间隙边距（米）

ZERO_POSITION = (0, 0, 0)  # 零点位置

# Mat collision box dimensions  # 厨房垫碰撞盒尺寸
MAT_W, MAT_L, THICK = 0.44, 0.30, 0.010  # 垫宽、垫长、厚度（米）

# Target point for pan  # 平底锅目标点
PAN_TARGET_LOCAL = (0.0, 0.0535, 0.18)  # 平底锅目标点局部位置

MAT_OFFSET = 1  # 垫偏移量（备用常数）


@register_env("bimanual_pick_place_pan")  # 注册环境名为 bimanual_pick_place_pan
class Bimanual_PickPlacePanEnv(BaseEnv):  # 双臂平底锅抓放环境类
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
        self._resting = 0  # 初始化静置计数
        self._drops = 0  # 初始化掉落计数
        self._mat_lo = self._mat_hi = self._mat_top_z = None  # 初始化垫包围盒下界、上界、顶面 Z
        self._inner_lo = self._inner_hi = None  # 初始化内部成功区下界、上界

    def _setup_scene(self) -> None:  # 场景搭建钩子
        hp_path = get_object_path("kitchen/hot_plate")  # 获取灶台资源路径
        mat_path = get_object_path("kitchen/kitchen_mat")  # 获取厨房垫资源路径
        pan_path = get_object_path("kitchen/pan")  # 获取平底锅资源路径

        self.hot_plate = self.scene.add_entity(  # 添加灶台实体
            gs.morphs.MJCF(  # 使用 MJCF 形态
                file=str(hp_path),  # 资源文件路径
                scale=HOT_PLATE_SCALE,  # 缩放
                pos=HOT_PLATE_BASE,  # 位置
                euler=(0.0, 0.0, -90.0),  # 欧拉角
                collision=False,  # 不参与碰撞
                visualization=True,  # 仅可视化
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        self.kitchen_mat = self.scene.add_entity(  # 添加厨房垫实体
            gs.morphs.MJCF(  # 使用 MJCF 形态
                file=str(mat_path),  # 资源文件路径
                scale=KITCHEN_MAT_SCALE,  # 缩放
                pos=MAT_BASE,  # 位置
                euler=(90.0, 0.0, 0.0),  # 欧拉角
                collision=False,  # 不参与碰撞
                visualization=True,  # 仅可视化
            ),
        )

        self.mat_collision = self.scene.add_entity(  # 添加厨房垫碰撞盒
            gs.morphs.Box(  # 使用盒子形态
                size=(MAT_W, MAT_L, THICK),  # 尺寸
                pos=(MAT_BASE[0], MAT_BASE[1], MAT_BASE[2] + THICK * 0.5),  # 位置（抬半厚）
                euler=(0.0, 0.0, 0.0),  # 欧拉角
                collision=True,  # 参与碰撞
                visualization=False,  # 不可视化
                fixed=True,  # 固定
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        self.pan = self.scene.add_entity(  # 添加平底锅实体
            gs.morphs.MJCF(file=str(pan_path), collision=True, pos=HOT_PLATE_BASE),  # 使用 MJCF 形态并置于灶台
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Aluminium(),  # 铝质表面
        )

        self.pan_target = self.scene.add_entity(  # 添加平底锅目标点实体
            gs.morphs.Sphere(  # 使用球体形态
                radius=0.01,  # 半径 0.01 米
                collision=False,  # 不参与碰撞
                quat=(0.5, -0.5, 0.5, 0.5),  # 四元数
                fixed=True,  # 固定
                pos=PAN_TARGET_LOCAL,  # 局部位置
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(255, 0.0, 0.0)),  # 红色表面
        )


        link_entities(  # 将目标点链接到平底锅
            parent_entity=self.pan,  # 父实体为平底锅
            child_entity=self.pan_target,  # 子实体为目标点
            parent_link_name=self.pan.links[0].name,  # 父链接名
            child_link_name=self.pan_target.links[0].name,  # 子链接名
        )



    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子
        self._resting = 0  # 清零静置计数
        self._drops = 0  # 清零掉落计数

        # SET HOT PLATES AND MAT CLOSE TO CENTER OF AABB  # 将灶台和垫置于 AABB 中心附近
        hot_plate_base = self.world_aabb.half("y", "low").center()  # 取 Y 轴下半区中心作为灶台基准
        hot_plate_base[0] *= 1.2  # X 方向放大 1.2 倍
        hot_plate_base[2] = -0.01  # 设 Z 为 -0.01
        self.hot_plate.set_pos(hot_plate_base, envs_idx=envs_idx)  # 设置灶台位置
        mat_base = self.world_aabb.half("y", "high").center()  # 取 Y 轴上半区中心作为垫基准
        mat_base[2] = -0.005  # 设 Z 为 -0.005
        self.kitchen_mat.set_pos(mat_base, envs_idx=envs_idx)  # 设置厨房垫位置
        mat_collision_base = (mat_base[0], mat_base[1], mat_base[2] + THICK * 0.5)  # 碰撞盒位置（抬半厚）
        self.mat_collision.set_pos(mat_collision_base, envs_idx=envs_idx)  # 设置碰撞盒位置



        burner_index = sample_index(  # 随机采样一个炉头索引
            BURNER_INDICES,  # 可选索引序列
            envs_idx,  # 环境索引
        )  # 随机选择一个炉头以放置平底锅
        burner_offset_xy = BURNERS_TENSOR[burner_index.squeeze(-1)].to(  # 按索引取炉头偏移并转到设备
            self.device,  # 目标设备
        )  # 去掉最后一维使形状为 (N,)
        hot_plate_center_xy = torch.tensor(  # 灶台基准 XY 张量
            hot_plate_base[:2],  # 取 XY 分量
            dtype=torch.float32,  # 浮点 32 位
            device=self.device,  # 放在设备上
        )  # 获取灶台基准 XY 张量
        burner_world_xy = (  # 炉头世界坐标
            hot_plate_center_xy + burner_offset_xy  # 灶台中心加炉头相对偏移
        )  # 加上相对灶台的偏移后得到炉头世界位置

        pan_pos = sample_around_point_xy(  # 围绕炉头采样平底锅位置
            anchor_xy=burner_world_xy,  # 锚定到某一炉头
            band_xy=PAN_HOTPLATE_SAMPLING,  # 采样带宽
            z=float(HOT_PLATE_Z + PAN_Z_OFFSET),  # Z 固定为灶台 Z 加偏移
            mode="circle",  # 圆形采样
            env_idx=envs_idx,  # 环境索引
        )


        yaw_half_range_rad = math.radians(YAW_DEG)  # 偏航半范围（弧度）
        yaw_randomizer = YawRandomizer(  # 创建偏航随机化器
            yaw_range=(-yaw_half_range_rad, yaw_half_range_rad),  # 偏航范围（+/- 半范围）
        )


        self.pan.set_pos(pan_pos, envs_idx=envs_idx)  # 设置平底锅位置


        pan_flat_base_quat = (  # 平放基准四元数
            0.5,
            0.5,
            -0.5,
            -0.5,
        )  # 使平底锅平放（默认是竖直的）
        pan_world_quat = yaw_randomizer.quat(  # 生成随机偏航四元数
            base_quat=pan_flat_base_quat,  # 基准为平放四元数
            frame="local",  # 局部坐标系
            env_idx=envs_idx,  # 环境索引
        )  # 随机偏航
        self.pan.set_quat(pan_world_quat, envs_idx=envs_idx)  # 设置为平放 + 随机偏航

        # Get AABB from the collision box, not the visual mat  # 从碰撞盒（而非可视化垫）获取 AABB
        mat_lo, mat_hi = self.mat_collision.get_AABB()  # 获取碰撞盒 AABB 下界与上界
        self.mat_lo, self.mat_hi = mat_lo.to(self.device), mat_hi.to(self.device)  # 转到设备并保存

        # mat_top_z is the top surface of the collision box  # mat_top_z 为碰撞盒顶面
        self._mat_top_z = float(self.mat_hi[2])  # 保存碰撞盒顶面 Z

        # Get inner bounds for success  # 获取成功判定的内部边界
        self._inner_lo = self.mat_lo[:2] + XY_MARGIN  # 内部下界 = 下界 XY + 容差
        self._inner_hi = self.mat_hi[:2] - XY_MARGIN  # 内部上界 = 上界 XY - 容差
