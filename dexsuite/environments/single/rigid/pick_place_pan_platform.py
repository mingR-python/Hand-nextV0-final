"""Single-arm pan pick-and-place onto a raised platform.

Variant of ``pick_place_pan`` (2026-09-09): the hot plate (with its four
burner spawn options) sits on the robot's left (+Y), and the kitchen mat sits
on the right (-Y) of the hot plate, raised 10 cm on a platform block. The
platform block is visual-only; the thin mat collision box on top is the
landing surface.
"""
# 模块文档字符串：单臂平底锅抓放到升高平台；电磁炉在机器人左侧(+Y)，厨房垫在右侧(-Y)并抬高 10cm 放在平台上，平台仅视觉，落点由薄垫碰撞盒决定

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 数学函数库（角度弧度转换）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 解析资产文件路径
from dexsuite.utils.randomizers import (  # 随机化工具
    YawRandomizer,  # 偏航角随机化器
    sample_in_aabb_center,  # 在工作空间 AABB 中心采样
    sample_index,  # 采样整数索引
)
from dexsuite.utils.robot_utils import link_entities  # 将两个实体刚性链接

# Simulation  # 仿真参数
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 子步数
HORIZON = 500  # 回合最大步数 500；20Hz 下即 25 秒（At 20hz this is 25 seconds）

# Success thresholds  # 成功判定阈值
XY_MARGIN = 0.04  # 目标区域内缩边距（米）
Z_TOL = 0.02  # 高度容差（米）
TCP_CLEARANCE = 0.08  # 工具中心点抬升净空（米）
REST_FRAMES = 5  # 判定静置连续帧数
REST_LIN_V_MAX = 0.05  # 静置最大线速度（米/秒）
REST_ANG_V_MAX = 0.50  # 静置最大角速度（弧度/秒）

# Scene  # 场景参数
HOT_PLATE_SCALE = 2  # 电磁炉缩放倍数
KITCHEN_MAT_SCALE = 0.8  # 厨房垫缩放倍数

# Layout (mirrored w.r.t. pick_place_pan: hot plate on +Y, mat on -Y)  # 布局（相对 pick_place_pan 镜像：炉在 +Y，垫在 -Y）
HOT_PLATE_Z = -0.01  # 电磁炉基准高度（米）
PAN_Z_OFFSET = 0.01  # 锅相对炉的 Z 向偏移（米）；Z offset for pan relative to hot plate
HOT_PLATE_Y_SHIFT = 0.20  # 电磁炉相对工作空间中心的 Y 向偏移（+Y 即左侧）；hot plate spawn offset from the workspace centre (+Y = left)
MAT_Y_OFFSET = -0.70  # 垫相对炉沿 Y 的偏移（-Y 即右侧）；2026-09-09 由 -0.55 改为 -0.70 并抬升 15cm；mat is this far along Y from the hot plate (-Y = right); was -0.55, +15 cm on 2026-09-09
PLATFORM_H = 0.10  # 平台高度：垫比桌面高这么多；platform height: mat sits this much higher than on the table
MAT_Z = -0.005 + PLATFORM_H  # 垫的 Z 基准 = 桌面高度 + 平台高度

HOT_PLATE_BASE = (0.65, HOT_PLATE_Y_SHIFT, HOT_PLATE_Z)  # 电磁炉基准位置
MAT_BASE = (HOT_PLATE_BASE[0], HOT_PLATE_BASE[1] + MAT_Y_OFFSET, MAT_Z)  # 垫基准位置（x 同炉，y 加偏移，z 用垫高度）

# Sampling  # 采样参数
BURNERS_POSITIONS = [(-0.07, 0.14), (-0.10, -0.17), (0.14, 0.17), (0.12, -0.15)]  # 四个灶眼相对炉的 XY 偏移
BURNER_INDICES = range(len(BURNERS_POSITIONS))  # 灶眼索引范围
BURNERS_TENSOR = torch.tensor(BURNERS_POSITIONS, dtype=torch.float32)  # 灶眼偏移转张量

PAN_HOTPLATE_SAMPLING = (0.03, 0.03)  # 锅在炉上的采样扰动半范围

# Pan orientation. PAN_FLAT_QUAT lays the pan flat with the handle pointing to
# world -X (toward the robot). HANDLE_YAW_DEG turns it about world Z so the
# handle points to -Y, i.e. toward the mat; YAW_DEG is the +/- random spread.
# 锅姿态：PAN_FLAT_QUAT 使锅平放、手柄指向世界 -X；HANDLE_YAW_DEG 绕世界 Z 使手柄转向 -Y（朝垫）；YAW_DEG 为随机偏航幅度
PAN_FLAT_QUAT = (0.5, 0.5, -0.5, -0.5)  # 锅平放基准四元数（手柄朝 -X）
HANDLE_YAW_DEG = 90.0  # 手柄朝垫方向的固定偏航（度）
YAW_DEG = 30.0  # 每回合随机偏航幅度（度）


def _yaw_z_quat_wxyz(deg: float) -> tuple[float, float, float, float]:  # 生成绕 Z 轴旋转 deg 度的四元数（WXYZ）
    half = math.radians(deg) * 0.5  # 半角（弧度）
    return (math.cos(half), 0.0, 0.0, math.sin(half))  # 绕 Z 轴旋转四元数（x=y=0）


def _quat_mul_wxyz(a, b):  # 四元数乘法（哈密顿积）
    """Hamilton product a*b (apply b first, then a), WXYZ convention."""
    # 函数文档字符串：WXYZ 约定下的四元数乘法 a*b（先施加 b 再施加 a）
    aw, ax, ay, az = a  # 解包 a 的四个分量
    bw, bx, by, bz = b  # 解包 b 的四个分量
    return (  # 返回哈密顿积结果
        aw * bw - ax * bx - ay * by - az * bz,  # w 分量
        aw * bx + ax * bw + ay * bz - az * by,  # x 分量
        aw * by - ax * bz + ay * bw + az * bx,  # y 分量
        aw * bz + ax * by - ay * bx + az * bw,  # z 分量
    )


# Flat pan with the handle toward the mat; the per-episode yaw is added on top.  # 平放且手柄朝垫的锅姿态，每回合在其上叠加随机偏航
PAN_BASE_QUAT = _quat_mul_wxyz(_yaw_z_quat_wxyz(HANDLE_YAW_DEG), PAN_FLAT_QUAT)  # 基准四元数 = 手柄偏航 × 平放四元数

# Mat collision box dimensions (the platform block shares the mat footprint)  # 垫碰撞盒尺寸（平台块与垫同占地）
MAT_W, MAT_L, THICK = 0.44, 0.30, 0.010  # 垫宽、垫长、厚度（米）
PLATFORM_COLOR = (0.55, 0.55, 0.58, 1.0)  # 平台颜色（RGBA）

# Target point for pan  # 锅的目标点
PAN_TARGET_LOCAL = (0.0, 0.0535, 0.18)  # 目标点相对锅本体的局部坐标


@register_env("pick_place_pan_platform")  # 以名称注册本环境
class PickPlacePanPlatformEnv(BaseEnv):  # 平底锅放到升高平台的环境类
    """Pick a pan off the hot plate (left) and place it on the raised mat (right)."""
    # 类文档字符串：把锅从电磁炉（左侧）取下放到升高的垫（右侧）上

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
            robot_options=robot,  # 机器人配置
            cameras_options=cameras,  # 相机配置
            sim_options=sim,  # 仿真配置
            render_mode=render_mode,  # 渲染模式
            seed=seed,  # 随机种子
            sim_dt=SIM_DT,  # 仿真时间步长
            substeps=SUBSTEPS,  # 子步数
            horizon=HORIZON,  # 回合长度
            **scene_kw,  # 透传场景参数
        )

    def _setup_scene(self) -> None:  # 搭建场景实体
        hp_path = get_object_path("kitchen/hot_plate")  # 电磁炉资产路径
        mat_path = get_object_path("kitchen/kitchen_mat")  # 厨房垫资产路径
        pan_path = get_object_path("kitchen/pan")  # 平底锅资产路径

        self.hot_plate = self.scene.add_entity(  # 添加电磁炉实体
            gs.morphs.MJCF(  # MJCF 加载
                file=str(hp_path),  # 文件路径
                scale=HOT_PLATE_SCALE,  # 缩放
                pos=HOT_PLATE_BASE,  # 初始位置
                euler=(0.0, 0.0, -90.0),  # 欧拉角
                collision=False,  # 关闭碰撞
                visualization=True,  # 开启可视化
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        # Visual-only platform block under the mat (no collision, per spec).  # 垫下方的仅视觉平台块（按规范无碰撞）
        self.platform = self.scene.add_entity(  # 添加平台块实体
            gs.morphs.Box(  # 盒体形状
                size=(MAT_W, MAT_L, PLATFORM_H),  # 尺寸（宽、长、高）
                pos=(MAT_BASE[0], MAT_BASE[1], MAT_BASE[2] - PLATFORM_H * 0.5),  # 位置（垫下方半平台高度）
                euler=(0.0, 0.0, 0.0),  # 无旋转
                collision=False,  # 无碰撞
                visualization=True,  # 可视化
                fixed=True,  # 固定
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=PLATFORM_COLOR),  # 平台颜色表面
        )

        self.kitchen_mat = self.scene.add_entity(  # 添加厨房垫实体
            gs.morphs.MJCF(  # MJCF 加载
                file=str(mat_path),  # 文件路径
                scale=KITCHEN_MAT_SCALE,  # 缩放
                pos=MAT_BASE,  # 初始位置
                euler=(90.0, 0.0, 0.0),  # 欧拉角（铺平）
                collision=False,  # 关闭碰撞
                visualization=True,  # 开启可视化
            ),
        )

        self.mat_collision = self.scene.add_entity(  # 添加垫隐形碰撞盒
            gs.morphs.Box(  # 盒体形状
                size=(MAT_W, MAT_L, THICK),  # 尺寸
                pos=(MAT_BASE[0], MAT_BASE[1], MAT_BASE[2] + THICK * 0.5),  # 位置（抬高半厚度）
                euler=(0.0, 0.0, 0.0),  # 无旋转
                collision=True,  # 开启碰撞
                visualization=False,  # 关闭可视化
                fixed=True,  # 固定
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        self.pan = self.scene.add_entity(  # 添加平底锅实体
            gs.morphs.MJCF(file=str(pan_path), collision=True, pos=HOT_PLATE_BASE),  # MJCF 加载、开启碰撞、初始在炉上
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Aluminium(),  # 铝制表面
        )

        self.pan_target = self.scene.add_entity(  # 添加锅上目标点实体
            gs.morphs.Sphere(  # 小球形状
                radius=0.01,  # 半径
                collision=False,  # 无碰撞
                quat=(0.5, -0.5, 0.5, 0.5),  # 四元数
                fixed=True,  # 固定
                pos=PAN_TARGET_LOCAL,  # 局部位置
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(255, 0.0, 0.0)),  # 红色表面
        )

        link_entities(  # 将目标点刚性链接到锅
            parent_entity=self.pan,  # 父实体：锅
            child_entity=self.pan_target,  # 子实体：目标点
            parent_link_name=self.pan.links[0].name,  # 锅第一连杆名
            child_link_name=self.pan_target.links[0].name,  # 目标点第一连杆名
        )

    def _on_episode_start(self, envs_idx: None) -> None:  # 每回合开始重新采样位姿
        hot_plate_base = sample_in_aabb_center(  # 在工作空间中心采样炉位置
            self.world_aabb,  # 工作空间包围盒
            env_idx=envs_idx,  # 环境索引
        ).clone()  # 克隆
        hot_plate_base[..., 0] *= 1.2  # x 方向拉伸 1.2 倍
        hot_plate_base[..., 0] += 0.10  # x 方向再远离机器人 +10cm（同 pick_place_pan）；+10 cm away from the robot (as in pick_place_pan)
        hot_plate_base[..., 1] += HOT_PLATE_Y_SHIFT  # y 方向移到左侧（+Y）；hot plate + burners on the left (+Y)
        hot_plate_base[..., 2] = HOT_PLATE_Z  # 固定高度
        self.hot_plate.set_pos(hot_plate_base, envs_idx=envs_idx)  # 设置炉位置

        # Mat on the right (-Y) of the hot plate, raised by the platform height.  # 垫在炉右侧（-Y），被平台抬高
        mat_base = hot_plate_base.clone()  # 克隆炉位置
        mat_base[..., 1] += MAT_Y_OFFSET  # y 方向加垫偏移
        mat_base[..., 2] = MAT_Z  # 用垫高度
        self.kitchen_mat.set_pos(mat_base, envs_idx=envs_idx)  # 设置厨房垫位置

        mat_collision_base = mat_base.clone()  # 克隆垫位置
        mat_collision_base[..., 2] += THICK * 0.5  # 碰撞盒抬高半厚度
        self.mat_collision.set_pos(mat_collision_base, envs_idx=envs_idx)  # 设置碰撞盒位置

        platform_base = mat_base.clone()  # 克隆垫位置作为平台基础
        platform_base[..., 2] -= PLATFORM_H * 0.5  # 平台顶与垫底齐平；block top flush with the mat underside
        self.platform.set_pos(platform_base, envs_idx=envs_idx)  # 设置平台位置

        rand_burner_index = sample_index(BURNER_INDICES, envs_idx).to("cpu")  # 随机采样灶眼索引（转 CPU）
        burner_offset_xy = BURNERS_TENSOR[rand_burner_index.squeeze(-1)].to(self.device)  # 取该灶眼 XY 偏移并放设备
        hot_plate_base_xy = torch.tensor(  # 炉基准 XY 转设备张量
            hot_plate_base[..., :2], dtype=torch.float32, device=self.device  # 取 XY 两项，浮点、设备
        )
        burner_world_xy = (hot_plate_base_xy + burner_offset_xy).reshape(-1, 2)  # 灶眼世界 XY
        pan_pos = torch.cat(  # 拼接锅位置
            [  # 列表：XY 与高度
                burner_world_xy,  # 灶眼世界 XY
                torch.full(  # 高度列
                    (burner_world_xy.shape[0], 1),  # 形状 (N, 1)
                    float(HOT_PLATE_Z + PAN_Z_OFFSET),  # 高度值 = 炉高 + 锅偏移
                    device=burner_world_xy.device,  # 设备一致
                    dtype=burner_world_xy.dtype,  # 类型一致
                ),
            ],
            dim=-1,  # 沿最后一维拼接
        )
        if envs_idx is None and self.n_envs == 1:  # 单环境
            pan_pos = pan_pos.squeeze(0)  # 去掉批维

        yaw_half_range_rad = math.radians(YAW_DEG)  # 偏航随机范围半值（弧度）
        yaw_randomizer = YawRandomizer(  # 构造偏航随机化器
            yaw_range=(-yaw_half_range_rad, yaw_half_range_rad),  # 对称范围
        )

        self.pan.set_pos(pan_pos, envs_idx=envs_idx)  # 设置锅位置

        # frame="local" pre-multiplies, i.e. yaws about WORLD Z: pan stays flat,
        # handle sweeps +/- YAW_DEG around the mat direction.
        # frame="local" 表示左乘，即绕世界 Z 轴偏航：锅保持平放，手柄绕朝垫方向扫过 ±YAW_DEG
        pan_world_quat = yaw_randomizer.quat(  # 生成世界四元数
            base_quat=PAN_BASE_QUAT,  # 基准四元数
            frame="local",  # 局部（左乘）施加
            env_idx=envs_idx,  # 环境索引
        )
        self.pan.set_quat(pan_world_quat, envs_idx=envs_idx)  # 设置锅姿态

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测
        pan_aabb = self.pan.get_AABB()  # 锅 AABB
        mat_aabb = self.mat_collision.get_AABB()  # 垫碰撞盒 AABB
        if mat_aabb.ndim == 2:  # 单环境
            mat_top_z = mat_aabb[1, 2:3]  # 取顶面 z（保留 (1,) 形状）；(1,) to avoid scalar () tensors
        else:  # 多环境
            mat_top_z = mat_aabb[..., 1, 2]  # 各环境顶面 z
        return {  # 返回额外观测字典
            "pan_pos": self.pan.get_pos(),  # 锅位置
            "pan_quat": self.pan.get_quat(),  # 锅四元数
            "pan_vel": self.pan.get_vel(),  # 锅线速度
            "pan_ang": self.pan.get_ang(),  # 锅角速度
            "pan_aabb_lo": pan_aabb[..., 0, :],  # 锅 AABB 下界
            "pan_aabb_hi": pan_aabb[..., 1, :],  # 锅 AABB 上界
            "mat_inner_lo": mat_aabb[..., 0, :2] + XY_MARGIN,  # 垫内区下界
            "mat_inner_hi": mat_aabb[..., 1, :2] - XY_MARGIN,  # 垫内区上界
            "mat_top_z": mat_top_z,  # 垫顶面高度
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定
        """Return True when the pan rests on the raised mat."""
        # 方法文档字符串：锅静置在升高的垫上时返回 True
        other = obs["state"]["other"]  # 取额外观测子字典
        pan_pos = other["pan_pos"]  # 锅位置
        pan_lo = other["pan_aabb_lo"]  # 锅 AABB 下界

        inner_lo = other["mat_inner_lo"]  # 垫内区下界
        inner_hi = other["mat_inner_hi"]  # 垫内区上界
        mat_top_z = other["mat_top_z"]  # 垫顶面高度

        xy_ok = (  # 锅中心 XY 是否在垫内区
            (pan_pos[..., 0] >= inner_lo[..., 0])  # x 下界
            & (pan_pos[..., 0] <= inner_hi[..., 0])  # x 上界
            & (pan_pos[..., 1] >= inner_lo[..., 1])  # y 下界
            & (pan_pos[..., 1] <= inner_hi[..., 1])  # y 上界
        )
        z_ok = torch.abs(pan_lo[..., 2] - mat_top_z) <= Z_TOL  # 锅底接近垫顶面

        return z_ok & xy_ok  # 高度与水平均满足
