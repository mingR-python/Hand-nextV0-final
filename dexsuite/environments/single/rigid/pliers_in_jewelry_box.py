"""Single-arm jewelry box environment.

A closed jewelry box (Artiverse asset) and a pair of pliers lie on the table. The robot must open
the lid and place the pliers inside the box.
"""
# 模块文档字符串：单臂首饰盒环境；闭合的首饰盒与一把钳子在桌上，机器人需打开盒盖并把钳子放入盒内

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 数学函数库（弧度转换、π）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 解析资产文件路径
from dexsuite.utils.articulation_utils import joint_q, quat_rotate_inverse_wxyz, set_joint_q  # 关节工具：读关节、四元数逆旋转、设关节
from dexsuite.utils.randomizers import YawRandomizer, sample_around_point_xy  # 偏航随机化、点周围 XY 采样

SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 2  # 子步数
HORIZON = 600  # 回合最大步数

TABLE_Z = -0.006  # 桌面高度（竞技场把桌面顶调到略低于 z=0）；vention table top (arena shifts the table so its top sits just below z = 0)
NOSLIP_ITERATIONS = 5  # 防滑迭代次数（接触求解稳定性）

# Box (25 x 15.6 x 12.7 cm; hinge on the asset's +y edge, yawed so it is on the far side from the robot)  # 盒子尺寸（25x15.6x12.7cm；铰链在资产 +y 边，偏航使其远离机器人一侧）
BOX_XY = (0.58, 0.18)  # 盒子基准 XY
BOX_BAND_XY = (0.02, 0.03)  # 盒子采样扰动半范围
BOX_YAW_DEG = -90.0  # 盒子基准偏航（度）
BOX_YAW_JITTER_DEG = 10.0  # 盒子偏航抖动幅度（度）
BOX_Z = TABLE_Z + 0.0635  # 盒子高度（桌面 + 半高）
LID_JOINT = "joint_2_to_1"  # 盒盖关节名
LID_MAX = math.pi / 2  # 盒盖最大开角（90 度）
CAVITY_HALF_X = 0.1094  # 盒腔半宽 x
CAVITY_HALF_Y = 0.0625  # 盒腔半宽 y
CAVITY_FLOOR_Z = -0.0479  # 盒腔底高度（盒连杆坐标系）；box-link frame
RIM_Z = 0.0459  # 盒缘高度

# Pliers (one rigid body, scaled 0.85 so the 16 x 9.7 cm footprint fits the 21.9 x 12.5 cm cavity within ~10 deg of yaw;
# at full size only +-3.5 deg would fit). Either face rests flat (tilt ~4 deg, 2.4 cm tall).
# 钳子（单刚体，缩放 0.85 使 16x9.7cm 占地能在约 10 度偏航内放入 21.9x12.5cm 盒腔；原尺寸仅 ±3.5 度可入）。任一面向下平放（倾斜约 4 度、高 2.4cm）
PLIERS_SCALE = 0.85  # 钳子缩放
PLIERS_XY = (0.42, -0.22)  # 钳子基准 XY
PLIERS_BAND_XY = (0.03, 0.04)  # 钳子采样扰动半范围
PLIERS_Z = TABLE_Z + 0.0142 * PLIERS_SCALE + 0.002  # 钳子静止高度（根高乘缩放，再 +2mm）；root height at rest, plus 2 mm
PLIERS_BASE_QUAT = (1.0, 0.0, 0.0, 0.0)  # 钳子基准四元数（单位四元数）

# Success  # 成功判定参数
CAVITY_MARGIN = 0.01  # 盒腔内侧边距（米）
FLOOR_TOL = 0.015  # 底面容差（双侧：落在腔底而非壁上）；two-sided: resting on the cavity floor, not on the wall rims
RIM_TOL = 0.03  # 盒缘高度容差
FLAT_MAX_HEIGHT = 0.04  # 平放最大高度 4cm（倚墙则 ≥6cm）；2.4 cm tall lying flat; leaning on a wall is >= 6 cm
REST_LIN_V_MAX = 0.05  # 静置最大线速度
LID_OPEN_MIN = math.radians(60.0)  # 盒盖最小开角（60 度）


@register_env("pliers_in_jewelry_box")  # 注册环境
class PliersInJewelryBoxEnv(BaseEnv):  # 钳子入首饰盒环境类
    """Open the jewelry box and put the pliers inside."""
    # 类文档字符串：打开首饰盒并把钳子放入

    VIEWER_SHADOWS = False  # 交互视口不显示阴影

    def __init__(self, *, robot, cameras, sim, render_mode: str | None, seed: int | None = None, **scene_kw):  # 构造函数
        scene_kw.setdefault("rigid_options", gs.options.RigidOptions(noslip_iterations=NOSLIP_ITERATIONS))  # 设置刚体选项的防滑迭代数
        super().__init__(  # 调用父类构造
            robot_options=robot,  # 机器人配置
            cameras_options=cameras,  # 相机配置
            sim_options=sim,  # 仿真配置
            render_mode=render_mode,  # 渲染模式
            seed=seed,  # 随机种子
            sim_dt=SIM_DT,  # 时间步长
            substeps=SUBSTEPS,  # 子步数
            horizon=HORIZON,  # 回合长度
            **scene_kw,  # 透传场景参数
        )

    def _setup_scene(self) -> None:  # 搭建场景：盒子与钳子
        self.box = self.scene.add_entity(  # 添加首饰盒实体
            gs.morphs.URDF(  # URDF 加载
                file=str(get_object_path("task/jewelry_box")),  # 首饰盒资产路径
                fixed=True,  # 固定
                batch_fixed_verts=True,  # 批复位时此固定模型的逐环境位姿；per-env poses of this fixed model in batched resets
                pos=(BOX_XY[0], BOX_XY[1], BOX_Z),  # 初始位置
                euler=(0.0, 0.0, BOX_YAW_DEG),  # 初始欧拉角（偏航）
                default_armature=1e-3,  # 默认阻尼
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self.pliers = self.scene.add_entity(  # 添加钳子实体
            gs.morphs.URDF(  # URDF 加载
                file=str(get_object_path("tools/pliers")),  # 钳子资产路径
                scale=PLIERS_SCALE,  # 缩放
                fixed=False,  # 非固定（可抓取）
                pos=(PLIERS_XY[0], PLIERS_XY[1], PLIERS_Z),  # 初始位置
                quat=PLIERS_BASE_QUAT,  # 初始四元数
                default_armature=1e-3,  # 默认阻尼
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

    def _on_episode_start(self, envs_idx) -> None:  # 每回合开始采样
        pos = sample_around_point_xy(BOX_XY, band_xy=BOX_BAND_XY, z=BOX_Z, env_idx=envs_idx)  # 采样盒子位置
        yaw0, jitter = math.radians(BOX_YAW_DEG), math.radians(BOX_YAW_JITTER_DEG)  # 基准偏航与抖动转弧度
        self.box.set_pos(pos, envs_idx=envs_idx)  # 设置盒子位置
        self.box.set_quat(YawRandomizer(yaw_range=(yaw0 - jitter, yaw0 + jitter)).quat(env_idx=envs_idx), envs_idx=envs_idx)  # 设置盒子偏航姿态（带抖动）
        set_joint_q(self.box, LID_JOINT, 0.0, envs_idx)  # 盒盖关节复位到 0（闭合）

        pliers_pos = sample_around_point_xy(PLIERS_XY, band_xy=PLIERS_BAND_XY, z=PLIERS_Z, env_idx=envs_idx)  # 采样钳子位置
        self.pliers.set_pos(pliers_pos, envs_idx=envs_idx)  # 设置钳子位置
        self.pliers.set_quat(YawRandomizer().quat(base_quat=PLIERS_BASE_QUAT, frame="world", env_idx=envs_idx), envs_idx=envs_idx)  # 设置钳子随机偏航姿态

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测
        aabb = self.pliers.get_AABB()  # 钳子 AABB
        lo, hi = aabb[..., 0, :], aabb[..., 1, :]  # AABB 下界与上界
        center = 0.5 * (lo + hi)  # 钳子包围盒中心
        box_pos, box_quat = self.box.get_pos(), self.box.get_quat()  # 盒子位置与姿态
        local = quat_rotate_inverse_wxyz(box_quat, center - box_pos)  # 钳子中心转到盒子局部坐标系
        in_xy = (local[..., 0].abs() <= CAVITY_HALF_X - CAVITY_MARGIN) & (local[..., 1].abs() <= CAVITY_HALF_Y - CAVITY_MARGIN)  # 中心 XY 是否在盒腔内缩范围内
        on_floor = (lo[..., 2] - (box_pos[..., 2] + CAVITY_FLOOR_Z)).abs() <= FLOOR_TOL  # 钳子底面是否贴盒腔底
        below_rim = hi[..., 2] <= box_pos[..., 2] + RIM_Z + RIM_TOL  # 钳子顶面是否低于盒缘
        flat = (hi[..., 2] - lo[..., 2]) <= FLAT_MAX_HEIGHT  # 钳子是否平放（高度小）
        lid_q = joint_q(self.box, LID_JOINT)  # 盒盖关节角度
        return {  # 返回额外观测字典
            "pliers_pos": center,  # 钳子中心位置
            "pliers_quat": self.pliers.get_quat(),  # 钳子四元数
            "pliers_vel": self.pliers.get_vel(),  # 钳子线速度
            "pliers_ang": self.pliers.get_ang(),  # 钳子角速度
            "pliers_aabb_lo": lo,  # 钳子 AABB 下界
            "pliers_aabb_hi": hi,  # 钳子 AABB 上界
            "pliers_in_box_frame": local,  # 钳子在盒子局部坐标
            "pliers_inside": (in_xy & on_floor & below_rim & flat).to(torch.float32)[..., None],  # 钳子是否在盒内（组合判定）
            "box_pos": box_pos,  # 盒子位置
            "box_quat": box_quat,  # 盒子姿态
            "lid_q": lid_q,  # 盒盖角度
            "lid_frac": (lid_q / LID_MAX).clamp(0.0, 1.0),  # 盒盖开度比例（0~1）
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定
        other = obs["state"]["other"]  # 额外观测
        inside = other["pliers_inside"][..., 0] > 0.5  # 钳子在盒内
        lid_open = other["lid_q"][..., 0] >= LID_OPEN_MIN  # 盒盖开角足够
        still = torch.linalg.norm(other["pliers_vel"], dim=-1) < REST_LIN_V_MAX  # 钳子已静置
        return inside & lid_open & still  # 三者均满足

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定
        return obs["state"]["other"]["pliers_pos"][..., 2] < TABLE_Z - 0.1  # 钳子掉落桌面以下
