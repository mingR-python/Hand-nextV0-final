"""Bimanual pot pick-and-place rigid environment.

The robot must lift a pot from a burner on the hot plate and place it onto a
kitchen mat using both arms.
"""
# 模块文档字符串：双臂锅抓放刚体环境；机器人需用双臂将锅从灶台炉头提起放到厨房垫上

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
SUBSTEPS = 2  # 每步子步数
HORIZON = 7000  # 回合最大步数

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

# Bimanual lift detection  # 双臂提起检测
GRAB_DIST = 0.10  # 每个 TCP 须在锅包围盒该距离内才算抓握
LIFT_Z_ABOVE = 0.020  # 锅底须高于出生底面该距离才算提起

# Scene  # 场景参数
HOT_PLATE_SCALE = 2  # 灶台缩放
KITCHEN_MAT_SCALE = 0.8  # 厨房垫缩放
POT_SCALE = 0.1  # 锅缩放

# Base poses  # 基准位姿
HOT_PLATE_Z = -0.01  # 灶台 Z 坐标
MAT_Z = -0.005  # 厨房垫 Z 坐标
POT_Z_OFFSET = 0.06  # 锅的 Z 偏移
HOT_PLATE_BASE = (0.5, -0.20, -0.01)  # 灶台基准位置
MAT_BASE = (HOT_PLATE_BASE[0], HOT_PLATE_BASE[1] + 0.55, -0.005)  # 厨房垫基准位置（灶台 Y 方向 +0.55）

# Sampling  # 采样参数
BURNERS_POSITIONS = [(-0.07, 0.14), (-0.10, -0.17), (0.14, 0.17), (0.12, -0.15)]  # 四个炉头相对灶台的位置
BURNER_INDICES = range(len(BURNERS_POSITIONS))  # 炉头索引序列
BURNERS_TENSOR = torch.tensor(BURNERS_POSITIONS, dtype=torch.float32)  # 炉头位置张量

POT_HOTPLATE_SAMPLING = (0.01, 0.01)  # 锅在灶台上的采样带宽（较小，锅需精确）
YAW_DEG = 20.0  # 偏航角度范围（度）

# Mat collision box dimensions  # 厨房垫碰撞盒尺寸
MAT_W, MAT_L, THICK = 0.44, 0.30, 0.010  # 垫宽、垫长、厚度（米）

# Target points for pot  # 锅的目标点
POT_TARGET_LEFT_LOCAL = (0, 0.076, 0.028)  # 锅左目标点局部位置
POT_TARGET_RIGHT_LOCAL = (0, -0.076, 0.028)  # 锅右目标点局部位置


@register_env("bimanual_pick_place_pot")  # 注册环境名为 bimanual_pick_place_pot
class BimanualPickPlacePotEnv(BaseEnv):  # 双臂锅抓放环境类
    """Pick a pot and place it on the mat using both arms."""
    # 类文档字符串：用双臂抓起锅并放到垫上

    allowed_modes = ("bimanual",)  # 允许的模式：仅双臂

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
        # runtime counters / cached bounds  # 运行时计数器/缓存边界
        self._resting = 0  # 静置计数
        self._drops = 0  # 掉落计数
        self._mat_lo = self._mat_hi = self._mat_top_z = None  # 初始化垫包围盒下界、上界、顶面 Z
        self._inner_lo = self._inner_hi = None  # 初始化内部成功区下界、上界
        # "carried with two arms" detector  # "双臂搬运"检测器
        self._spawn_bottom_z = None  # 出生底面 Z
        self._lifted_by_two = False  # 是否被双臂提起标志

    # -------------------------- scene setup --------------------------  # 场景搭建分节
    def _setup_scene(self) -> None:  # 场景搭建钩子
        hp_path = get_object_path("kitchen/hot_plate")  # 获取灶台资源路径
        mat_path = get_object_path("kitchen/kitchen_mat")  # 获取厨房垫资源路径
        pot_path = get_object_path("partnet/pot/mobility.urdf")  # 获取锅 URDF 资源路径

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

        # The pot itself (URDF, rigid)  # 锅本体（URDF，刚体）
        self.pot = self.scene.add_entity(  # 添加锅实体
            gs.morphs.URDF(  # 使用 URDF 形态
                file=str(pot_path),  # 资源文件路径
                collision=True,  # 参与碰撞
                scale=POT_SCALE,  # 缩放
                euler=(0.0, 0.0, 0.0),  # 欧拉角
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Aluminium(),  # 铝质表面
        )

        self.pot_target_left = self.scene.add_entity(  # 添加锅左目标点实体
            gs.morphs.Sphere(  # 使用球体形态
                radius=0.0075,  # 半径 0.0075 米
                collision=False,  # 不参与碰撞
                quat=(0.5, -0.5, 0.5, 0.5),  # 四元数
                fixed=True,  # 固定
                pos=POT_TARGET_LEFT_LOCAL,  # 局部位置
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(255, 0.0, 0.0)),  # 红色表面
        )
        link_entities(  # 将左目标点链接到锅
            parent_entity=self.pot,  # 父实体为锅
            child_entity=self.pot_target_left,  # 子实体为左目标点
            parent_link_name=self.pot.links[0].name,  # 父链接名
            child_link_name=self.pot_target_left.links[0].name,  # 子链接名
        )

        self.pot_target_right = self.scene.add_entity(  # 添加锅右目标点实体
            gs.morphs.Sphere(  # 使用球体形态
                radius=0.0075,  # 半径 0.0075 米
                collision=False,  # 不参与碰撞
                quat=(0.5, -0.5, 0.5, 0.5),  # 四元数
                fixed=True,  # 固定
                pos=POT_TARGET_RIGHT_LOCAL,  # 局部位置
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(255, 0.0, 0.0)),  # 红色表面
        )
        link_entities(  # 将右目标点链接到锅
            parent_entity=self.pot,  # 父实体为锅
            child_entity=self.pot_target_right,  # 子实体为右目标点
            parent_link_name=self.pot.links[0].name,  # 父链接名
            child_link_name=self.pot_target_right.links[0].name,  # 子链接名
        )

    # ----------------------- episode lifecycle -----------------------  # 回合生命周期分节
    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子
        self._resting = 0  # 清零静置计数
        self._drops = 0  # 清零掉落计数
        self._lifted_by_two = False  # 复位双臂提起标志
        self._spawn_bottom_z = None  # 清空出生底面 Z

        # Pot randomization  # 锅随机化
        burner_index = sample_index(BURNER_INDICES, envs_idx)  # 随机采样一个炉头索引
        burner_offset_xy = BURNERS_TENSOR[burner_index.squeeze(-1)].to(self.device)  # 取炉头偏移并转到设备
        hot_plate_origin_xy = torch.tensor(  # 灶台基准 XY 张量
            HOT_PLATE_BASE[:2],  # 取 XY 分量
            dtype=torch.float32,  # 浮点 32 位
            device=self.device,  # 放在设备上
        )
        burner_world_xy = hot_plate_origin_xy + burner_offset_xy  # 炉头世界坐标 = 灶台基准 + 偏移

        pot_pos = sample_around_point_xy(  # 围绕炉头采样锅位置
            anchor_xy=burner_world_xy,  # 锚定到炉头
            band_xy=POT_HOTPLATE_SAMPLING,  # 较小采样带宽
            z=float(HOT_PLATE_Z + POT_Z_OFFSET),  # Z 固定为灶台 Z 加偏移
            mode="circle",  # 圆形采样
            env_idx=envs_idx,  # 环境索引
        )
        self.pot.set_pos(pot_pos, envs_idx=envs_idx)  # 设置锅位置

        # Yaw randomization  # 偏航随机化
        yaw_half_range_rad = math.radians(YAW_DEG)  # 偏航半范围（弧度）
        yaw_randomizer = YawRandomizer(  # 创建偏航随机化器
            yaw_range=(-yaw_half_range_rad, yaw_half_range_rad),  # 偏航范围（+/- 半范围）
        )
        # Pot URDF is oriented correctly  # 锅 URDF 朝向已正确
        pot_world_quat = yaw_randomizer.quat(  # 生成随机偏航四元数
            base_quat=None,  # 无额外基准四元数
            frame="local",  # 局部坐标系
            env_idx=envs_idx,  # 环境索引
        )
        self.pot.set_quat(pot_world_quat, envs_idx=envs_idx)  # 设置锅四元数

        # Cache mat AABB (lo/hi on XY and top-Z)  # 缓存垫 AABB（XY 上下界及顶面 Z）
        mat_lo, mat_hi = self.mat_collision.get_AABB()  # 获取碰撞盒 AABB 下界与上界
        self.mat_lo, self.mat_hi = (  # 保存垫下界与上界
            mat_lo.to(self.device),  # 下界转到设备
            mat_hi.to(  # 上界转到设备
                self.device,  # 目标设备
            ),
        )
        self._mat_top_z = float(self.mat_hi[2])  # 保存碰撞盒顶面 Z
        self._inner_lo = self.mat_lo[:2] + XY_MARGIN  # 内部下界 = 下界 XY + 容差
        self._inner_hi = self.mat_hi[:2] - XY_MARGIN  # 内部上界 = 上界 XY - 容差

        # Remember spawn bottom-Z for "lifted" check  # 记录出生底面 Z 用于"提起"判定
        pot_aabb = self.pot.get_AABB()  # 获取锅 AABB
        self._spawn_bottom_z = float(pot_aabb[0, 2].item())  # 保存出生底面 Z

    # --------------------------- helpers -----------------------------  # 辅助函数分节
    @staticmethod  # 静态方法装饰器
    def _tcp(obs, side: str) -> torch.Tensor:  # 读取指定侧夹爪 TCP 位置
        return obs["state"][side]["gripper"]["tcp_pos"]  # 返回该侧夹爪 TCP 位置

    @staticmethod  # 静态方法装饰器
    def _overlap_point_aabb(  # 判断点是否落在 AABB 内
        p: torch.Tensor,  # 待判断点
        lo: torch.Tensor,  # AABB 下界
        hi: torch.Tensor,  # AABB 上界
    ) -> bool:  # 返回布尔值
        return bool((p >= lo).all() and (p <= hi).all())  # 点同时不小于下界且不大于上界则在内

    @staticmethod  # 静态方法装饰器
    def _dist_point_aabb(  # 计算点到 AABB 的距离
        p: torch.Tensor,  # 待计算点
        lo: torch.Tensor,  # AABB 下界
        hi: torch.Tensor,  # AABB 上界
    ) -> torch.Tensor:  # 返回距离张量
        clamped = torch.minimum(torch.maximum(p, lo), hi)  # 将点裁剪到 AABB 内（投影点）
        return torch.linalg.vector_norm(p - clamped)  # 返回点到投影点的欧氏距离
