"""Single-arm pan pick-and-place rigid environment.

The robot must move a frying pan from a burner on the hot plate onto a kitchen
mat.
"""
# 模块文档字符串：单臂平底锅抓放刚体环境，机器人需把煎锅从电磁炉灶眼移到厨房垫上

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 数学函数库（此处用于角度弧度转换）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器，把本环境登记进全局注册表
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 根据资产名解析物体文件路径
from dexsuite.utils.randomizers import (  # 随机化工具
    YawRandomizer,  # 偏航角随机化器
    sample_in_aabb_center,  # 在工作空间 AABB 中心采样
    sample_index,  # 采样整数索引
)
from dexsuite.utils.robot_utils import link_entities  # 将两个实体刚性链接（锅与目标点）

# Simulation  # 仿真相关参数
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 每步子步数
HORIZON = 500  # 回合最大步数 500；20Hz 下即 25 秒（At 20hz this is 25 seconds）

# Success thresholds  # 成功判定阈值
XY_MARGIN = 0.04  # 目标区域内缩边距（米）
Z_TOL = 0.02  # 高度容差（米）
TCP_CLEARANCE = 0.08  # 工具中心点抬升净空（米）
REST_FRAMES = 5  # 判定静置所需的连续帧数
REST_LIN_V_MAX = 0.05  # 判定静置的最大线速度（米/秒）
REST_ANG_V_MAX = 0.50  # 判定静置的最大角速度（弧度/秒）

# Scene  # 场景相关参数
HOT_PLATE_SCALE = 2  # 电磁炉缩放倍数
KITCHEN_MAT_SCALE = 0.8  # 厨房垫缩放倍数

# Base poses  # 基准位姿
HOT_PLATE_Z = -0.01  # 电磁炉基准高度（米）
PAN_Z_OFFSET = 0.01  # 锅相对电磁炉的 Z 向偏移（米）；Z offset for pan relative to hot plate

HOT_PLATE_BASE = (0.65, -0.10, -0.01)  # 电磁炉基准位置（x, y, z）
MAT_BASE = (HOT_PLATE_BASE[0], HOT_PLATE_BASE[1] + 0.55, -0.005)  # 厨房垫基准位置（x 同炉，y 偏移 +0.55，z=-0.005）

# Sampling  # 采样参数
BURNERS_POSITIONS = [(-0.07, 0.14), (-0.10, -0.17), (0.14, 0.17), (0.12, -0.15)]  # 四个灶眼相对电磁炉的 XY 偏移
BURNER_INDICES = range(len(BURNERS_POSITIONS))  # 灶眼索引范围（0..3）
BURNERS_TENSOR = torch.tensor(BURNERS_POSITIONS, dtype=torch.float32)  # 灶眼偏移转成浮点张量便于索引

PAN_HOTPLATE_SAMPLING = (0.03, 0.03)  # 锅在电磁炉上的采样扰动半范围
YAW_DEG = 20.0  # 锅偏航角随机扰动幅度（度）


# Mat collision box dimensions  # 垫碰撞盒尺寸
MAT_W, MAT_L, THICK = 0.44, 0.30, 0.010  # 垫宽、垫长、厚度（米）

# Target point for pan  # 锅的目标点
PAN_TARGET_LOCAL = (0.0, 0.0535, 0.18)  # 目标点相对锅本体的局部坐标


@register_env("pick_place_pan")  # 以名称 "pick_place_pan" 注册本环境
class PickPlacePanEnv(BaseEnv):  # 平底锅抓放环境类，继承 BaseEnv
    """Pick and place a pan onto a kitchen mat."""
    # 类文档字符串：抓取平底锅并放到厨房垫上

    def __init__(  # 构造函数
        self,
        *,
        robot,  # 机器人配置
        cameras,  # 相机配置
        sim,  # 仿真配置
        render_mode: str | None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kw,  # 其余透传场景参数
    ):
        super().__init__(  # 调用父类构造函数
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

    def _setup_scene(self) -> None:  # 搭建场景：创建电磁炉、垫、锅等实体
        hp_path = get_object_path("kitchen/hot_plate")  # 解析电磁炉资产路径
        mat_path = get_object_path("kitchen/kitchen_mat")  # 解析厨房垫资产路径
        pan_path = get_object_path("kitchen/pan")  # 解析平底锅资产路径

        self.hot_plate = self.scene.add_entity(  # 添加电磁炉实体
            gs.morphs.MJCF(  # 使用 MJCF 描述加载
                file=str(hp_path),  # 资产文件路径
                scale=HOT_PLATE_SCALE,  # 缩放倍数
                pos=HOT_PLATE_BASE,  # 初始位置
                euler=(0.0, 0.0, -90.0),  # 初始欧拉角（绕 z 旋转 -90 度）
                collision=False,  # 关闭碰撞
                visualization=True,  # 开启可视化
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        self.kitchen_mat = self.scene.add_entity(  # 添加厨房垫实体
            gs.morphs.MJCF(  # 使用 MJCF 描述加载
                file=str(mat_path),  # 资产文件路径
                scale=KITCHEN_MAT_SCALE,  # 缩放倍数
                pos=MAT_BASE,  # 初始位置
                euler=(90.0, 0.0, 0.0),  # 初始欧拉角（绕 x 旋转 90 度铺平）
                collision=False,  # 关闭碰撞
                visualization=True,  # 开启可视化
            ),
        )

        self.mat_collision = self.scene.add_entity(  # 添加垫的隐形碰撞盒
            gs.morphs.Box(  # 使用盒体形状
                size=(MAT_W, MAT_L, THICK),  # 盒体尺寸
                pos=(MAT_BASE[0], MAT_BASE[1], MAT_BASE[2] + THICK * 0.5),  # 位置（垫面中心抬高半厚度）
                euler=(0.0, 0.0, 0.0),  # 无旋转
                collision=True,  # 开启碰撞
                visualization=False,  # 关闭可视化
                fixed=True,  # 固定不动
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        self.pan = self.scene.add_entity(  # 添加平底锅实体
            gs.morphs.MJCF(file=str(pan_path), collision=True, pos=HOT_PLATE_BASE),  # MJCF 加载，开启碰撞，初始在炉上
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Aluminium(),  # 铝制表面
        )

        self.pan_target = self.scene.add_entity(  # 添加锅上目标点实体
            gs.morphs.Sphere(  # 使用小球形状
                radius=0.01,  # 半径 1 厘米
                collision=False,  # 关闭碰撞
                quat=(0.5, -0.5, 0.5, 0.5),  # 小球初始四元数
                fixed=True,  # 固定
                pos=PAN_TARGET_LOCAL,  # 初始局部位置
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(255, 0.0, 0.0)),  # 红色表面
        )

        link_entities(  # 将目标点刚性链接到锅上
            parent_entity=self.pan,  # 父实体：锅
            child_entity=self.pan_target,  # 子实体：目标点
            parent_link_name=self.pan.links[0].name,  # 锅的第一根连杆名
            child_link_name=self.pan_target.links[0].name,  # 目标点的第一根连杆名
        )

    def _on_episode_start(self, envs_idx: None) -> None:  # 每回合开始：重新采样物体位姿
        hot_plate_base = sample_in_aabb_center(  # 在工作空间 AABB 中心采样电磁炉位置
            self.world_aabb,  # 工作空间包围盒
            env_idx=envs_idx,  # 环境索引
        ).clone()  # 克隆以免就地修改原张量
        hot_plate_base[...,0] *=1.2  # x 方向拉伸 1.2 倍（远离机器人）
        hot_plate_base[...,1] -= 0.2  # y 方向偏移 -0.2
        hot_plate_base[...,2] = -0.01  # 固定高度 -0.01
        self.hot_plate.set_pos(hot_plate_base,envs_idx = envs_idx)  # 设置电磁炉位置
        mat_base = hot_plate_base.clone()  # 克隆炉位置作为垫位置基础
        mat_base[...,1] += 0.55  # 垫在 y 方向偏移 +0.55
        mat_base[...,2] = -0.005  # 垫高度 -0.005
        self.kitchen_mat.set_pos(mat_base, envs_idx = envs_idx)  # 设置厨房垫位置
        mat_collision_base = mat_base.clone()  # 克隆垫位置作为碰撞盒基础
        mat_collision_base[...,2] += THICK * 0.5  # 碰撞盒抬高半厚度
        self.mat_collision.set_pos(mat_collision_base,envs_idx = envs_idx)  # 设置碰撞盒位置

        rand_burner_index = sample_index(BURNER_INDICES, envs_idx).to("cpu") # 随机采样一个灶眼索引（get a random burner index i.e. choose a random burner to place the pan on）
        burner_offset_xy = BURNERS_TENSOR[rand_burner_index.squeeze(-1)].to(self.device) # 取出该灶眼的 XY 偏移，并压成 (N,) 形状放到设备上（make it shape (N,) instead of (N,1)）
        hot_plate_base_xy = torch.tensor(hot_plate_base[...,:2], dtype=torch.float32, device=self.device) # 取电磁炉基准 XY 转成设备张量（get the hotplate's base XY as a tensor）
        burner_world_xy = (hot_plate_base_xy + burner_offset_xy).reshape(-1, 2) # 炉基准加灶眼偏移得灶眼世界 XY（position of the burner with the offset of the burners relative to the hotplate）
        pan_pos =torch.cat([burner_world_xy, torch.full((burner_world_xy.shape[0], 1), float(HOT_PLATE_Z + PAN_Z_OFFSET), device=burner_world_xy.device, dtype=burner_world_xy.dtype)], dim=-1)  # 锅位置 = 灶眼 XY 拼接带 Z 偏移的高度（pan position is burner position with Z offset）
        if envs_idx is None and self.n_envs == 1:  # 单环境且未指定索引时
            pan_pos = pan_pos.squeeze(0)  # 去掉批维


        yaw_half_range_rad = math.radians(YAW_DEG)  # 偏航角随机范围的一半（弧度）
        yaw_randomizer = YawRandomizer(  # 构造偏航随机化器
            yaw_range=(-yaw_half_range_rad, yaw_half_range_rad),  # 对称偏航角范围
        )

        self.pan.set_pos(pan_pos, envs_idx=envs_idx)  # 设置锅的位置

        pan_flat_base_quat = (  # 锅平放的基准四元数
            0.5,  # 四元数 w 分量
            0.5,  # 四元数 x 分量
            -0.5,  # 四元数 y 分量
            -0.5,  # 四元数 z 分量
        )  # 使锅平放（默认是竖直的）；Make the pan lay flat (default is vertical)

        pan_world_quat = yaw_randomizer.quat(  # 生成带随机偏航的世界四元数
            base_quat=pan_flat_base_quat,  # 基准四元数（平放）
            frame="local",  # 在局部坐标系施加偏航
            env_idx=envs_idx,  # 环境索引
        )  # 随机偏航；random yaw

        self.pan.set_quat(pan_world_quat, envs_idx=envs_idx)  # 设置锅姿态（平放 + 随机偏航）；flat + random yaw

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 返回额外观测（锅与垫的几何量）
        pan_aabb = self.pan.get_AABB()  # 获取锅的 AABB 包围盒
        mat_aabb = self.mat_collision.get_AABB()  # 获取垫碰撞盒的 AABB
        if mat_aabb.ndim == 2:  # 若 AABB 是二维（单环境）
            mat_top_z = mat_aabb[1, 2:3]  # 取顶面 z 并保留 (1,) 形状避免标量张量；(1,) to avoid scalar () tensors
        else:  # 多环境
            mat_top_z = mat_aabb[..., 1, 2]  # 取每个环境顶面 z
        return {  # 返回额外观测字典
            "pan_pos": self.pan.get_pos(),  # 锅中心位置
            "pan_quat": self.pan.get_quat(),  # 锅四元数姿态
            "pan_vel": self.pan.get_vel(),  # 锅线速度
            "pan_ang": self.pan.get_ang(),  # 锅角速度
            "pan_aabb_lo": pan_aabb[..., 0, :],  # 锅 AABB 下界
            "pan_aabb_hi": pan_aabb[..., 1, :],  # 锅 AABB 上界
            "mat_inner_lo": mat_aabb[..., 0, :2] + XY_MARGIN,  # 垫内区下界（内缩边距）
            "mat_inner_hi": mat_aabb[..., 1, :2] - XY_MARGIN,  # 垫内区上界（内缩边距）
            "mat_top_z": mat_top_z,  # 垫顶面高度
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定
        """Return True when the pan has rested on the mat for REST_FRAMES steps."""
        # 方法文档字符串：锅在垫上静置 REST_FRAMES 步后返回 True
        other = obs["state"]["other"]  # 取额外观测子字典
        pan_pos = other["pan_pos"]  # 锅位置
        pan_lo = other["pan_aabb_lo"]  # 锅 AABB 下界

        inner_lo = other["mat_inner_lo"]  # 垫内区下界
        inner_hi = other["mat_inner_hi"]  # 垫内区上界
        mat_top_z = other["mat_top_z"]  # 垫顶面高度

        xy_ok = (  # 判断锅中心 XY 是否落在垫内区
            (pan_pos[..., 0] >= inner_lo[..., 0])  # x 不小于下界
            & (pan_pos[..., 0] <= inner_hi[..., 0])  # x 不大于上界
            & (pan_pos[..., 1] >= inner_lo[..., 1])  # y 不小于下界
            & (pan_pos[..., 1] <= inner_hi[..., 1])  # y 不大于上界
        )
        z_ok = torch.abs(pan_lo[..., 2] - mat_top_z) <= Z_TOL  # 锅底接近垫顶面（高度容差内）

        return z_ok & xy_ok  # 高度与水平均满足才成功
