"""Single-arm safe stowing environment.

The safe (Artiverse asset) stands in the +x/+y quadrant with its door closed and bolted, exactly as in
``open_safe``. A red mug sits on the table; the robot must turn the handle a quarter turn to retract the
bolt, swing the door open, put the mug inside the safe and push the door shut.
"""
# 模块文档字符串：单臂保险箱收纳环境；保险箱立于 +x/+y 象限、门闭合上锁（同 open_safe），桌上有个红杯子，机器人需转动把手退锁、开门、把杯子放入并关门

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 数学函数库（弧度转换）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.single.rigid.open_safe import TABLE_Z, OpenSafeEnv  # 复用开保险箱环境的桌高常量与基类
from dexsuite.utils import get_object_path  # 解析资产文件路径
from dexsuite.utils.articulation_utils import quat_rotate_inverse_wxyz  # 四元数逆旋转（世界转局部）
from dexsuite.utils.randomizers import YawRandomizer, sample_around_point_xy  # 随机化工具

HORIZON = 1200  # 回合最大步数（退锁、开门、收纳、关门）；unbolt, open, stow, close

# Mug (YCB red mug, AABB 11.9 x 9.4 x 8.3 cm; body origin 2.83 cm above the base, handle 6.9 cm out along +x)  # 杯子（YCB 红杯，AABB 11.9x9.4x8.3cm；本体原点在底上方 2.83cm，把手沿 +x 伸出 6.9cm）
MUG_XY = (0.34, 0.07)  # 杯子基准 XY（离手初始 TCP 22cm，碰撞壳在门扫掠区外 ≥2cm）；collision hull >= 2 cm outside the door's sweep at the worst safe/mug jitter corner, 22 cm from the hand's home tcp
MUG_BAND_XY = (0.02, 0.03)  # 杯子采样扰动半范围
MUG_Z = TABLE_Z + 0.0283  # 杯子高度（本体原点离底 2.83cm）
MUG_YAW_JITTER_DEG = 15.0  # 杯子偏航抖动幅度（度）

# Safe cavity, safe-link frame (walls x +-0.146, back y 0.165, floor z -0.181, ceiling z 0.279; front opening y -0.207).
# Two fixed shelves split it into 14.9 / 11.5 / 17.6 cm tall compartments; the 8.3 cm mug fits any of them.
# 保险箱腔体（保险箱连杆系：壁 x±0.146、后 y 0.165、底 z-0.181、顶 z0.279；前开口 y-0.207），两块固定隔板分成 14.9/11.5/17.6cm 高的隔间，8.3cm 杯子可放入任一隔间
CAVITY_HALF_X = 0.146 - 0.015  # 腔体半宽（内缩 1.5cm）
DOOR_BACK_Y = -0.154  # 闭合门板背面 y 坐标；back face of the closed door slab
CAVITY_Y = (DOOR_BACK_Y - 0.005, 0.15)  # 腔体 y 区间（前界按杯子最前顶点留 5mm 穿透余量，后界按中心）；front bound on the mug's front-most collision vertex (5 mm penetration slack), back bound on its centre
CAVITY_Z = (-0.20, 0.28)  # 腔体 z 区间

# Success  # 成功判定参数
DOOR_CLOSED = math.radians(5.0)  # 判定门已关的角阈值（5 度）
REST_LIN_V_MAX = 0.05  # 静置最大线速度


@register_env("stow_in_safe")  # 注册环境
class StowInSafeEnv(OpenSafeEnv):  # 收纳入保险箱环境类，继承开保险箱环境
    """Unbolt and open the safe, put the mug inside, then close the door."""
    # 类文档字符串：退锁开门，把杯子放入，然后关门

    def __init__(self, *, robot, cameras, sim, render_mode: str | None, seed: int | None = None, **scene_kw):  # 构造函数
        super().__init__(robot=robot, cameras=cameras, sim=sim, render_mode=render_mode, seed=seed, **scene_kw)  # 调用父类构造
        self.horizon = HORIZON  # 覆盖回合长度为收纳场景专用值

    def _setup_scene(self) -> None:  # 搭建场景：先父类（保险箱），再加杯子
        super()._setup_scene()  # 调用父类搭建保险箱
        self.mug = self.scene.add_entity(  # 添加杯子实体
            gs.morphs.MJCF(file=str(get_object_path("kitchen/mug")), pos=(MUG_XY[0], MUG_XY[1], MUG_Z)),  # MJCF 加载杯子并指定初始位置
            material=gs.materials.Rigid(),  # 刚体材质
        )

    def _on_episode_start(self, envs_idx) -> None:  # 每回合开始采样
        super()._on_episode_start(envs_idx)  # 调用父类（保险箱）复位
        jitter = math.radians(MUG_YAW_JITTER_DEG)  # 杯子偏航抖动（弧度）
        self.mug.set_pos(sample_around_point_xy(MUG_XY, band_xy=MUG_BAND_XY, z=MUG_Z, env_idx=envs_idx), envs_idx=envs_idx)  # 采样并设置杯子位置
        self.mug.set_quat(YawRandomizer(yaw_range=(-jitter, jitter)).quat(env_idx=envs_idx), envs_idx=envs_idx)  # 设置杯子随机偏航姿态

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测（父类基础上加杯子）
        extras = super()._get_extra_obs()  # 取父类额外观测
        aabb = self.mug.get_AABB()  # 杯子 AABB
        lo, hi = aabb[..., 0, :], aabb[..., 1, :]  # 下界与上界
        safe_pos, safe_quat = extras["safe_pos"], extras["safe_quat"]  # 保险箱位置与姿态
        local = quat_rotate_inverse_wxyz(safe_quat, 0.5 * (lo + hi) - safe_pos)  # 杯子中心转到保险箱局部坐标
        verts = quat_rotate_inverse_wxyz(safe_quat[..., None, :], self.mug.get_verts() - safe_pos[..., None, :])  # 杯子各顶点转到保险箱局部坐标
        inside = (  # 判断杯子是否整体在腔体内
            (local[..., 0].abs() <= CAVITY_HALF_X)  # 中心 x 在腔体半宽内
            & (verts[..., 1].amin(dim=-1) >= CAVITY_Y[0])  # 最前顶点 y 不越过前界
            & (local[..., 1] <= CAVITY_Y[1])  # 中心 y 不越过后界
            & (local[..., 2] >= CAVITY_Z[0])  # 中心 z 不低于底
            & (local[..., 2] <= CAVITY_Z[1])  # 中心 z 不高于顶
        )
        extras.update(  # 在父类字典中补充杯子相关量
            {
                "mug_pos": self.mug.get_pos(),  # 杯子位置
                "mug_quat": self.mug.get_quat(),  # 杯子姿态
                "mug_vel": self.mug.get_vel(),  # 杯子线速度
                "mug_aabb_lo": lo,  # 杯子 AABB 下界
                "mug_aabb_hi": hi,  # 杯子 AABB 上界
                "mug_in_safe_frame": local,  # 杯子在保险箱局部坐标
                "mug_inside": inside.to(torch.float32)[..., None],  # 杯子是否在腔体内
            }
        )
        return extras  # 返回合并后的额外观测

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定
        other = obs["state"]["other"]  # 额外观测
        unlocked = other["unlocked"][..., 0] > 0.5  # 已退锁
        inside = other["mug_inside"][..., 0] > 0.5  # 杯子在腔体内
        still = torch.linalg.norm(other["mug_vel"], dim=-1) < REST_LIN_V_MAX  # 杯子静置
        closed = other["door_q"][..., 0] <= DOOR_CLOSED  # 门已关闭
        return unlocked & inside & still & closed  # 全部满足

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定
        return obs["state"]["other"]["mug_pos"][..., 2] < TABLE_Z - 0.1  # 杯子掉落桌面以下
