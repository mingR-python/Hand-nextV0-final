"""Single-arm toaster environment.

A slice of toast lies flat on the table; the robot must stand it in one of the two slots of the
SMEG toaster (Artiverse asset, 1.5x) and push the lever down.
"""
# 模块文档字符串：单臂烤面包机环境；一片吐司平放在桌上，机器人需把它立进 SMEG 烤面包机（1.5 倍）两个槽之一并压下拨杆

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 数学函数库
import os  # 操作系统接口（读环境变量）
from pathlib import Path  # 路径对象处理

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 解析资产文件路径
from dexsuite.utils.articulation_utils import joint_q, quat_rotate_inverse_wxyz, set_joint_q  # 关节工具
from dexsuite.utils.randomizers import YawRandomizer, sample_around_point_xy  # 随机化工具

SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 2  # 子步数
HORIZON = 600  # 回合最大步数；20Hz 下即 30 秒（30 s at 20 Hz）

TABLE_Z = -0.006  # 桌面高度；vention table top (arena shifts the table so its top sits just below z = 0)
NOSLIP_ITERATIONS = 5  # 防滑迭代次数

# Toaster (asset frame is unscaled metres; everything below is pre-multiplied by SCALE)  # 烤面包机（资产单位为米；以下均乘 SCALE）
SCALE = 1.5  # 烤面包机缩放
TOASTER_XY = (0.60, 0.22)  # 烤面包机基准 XY
TOASTER_BAND_XY = 0.02  # 采样扰动半范围
TOASTER_YAW_DEG = 90.0  # 基准偏航（槽沿世界 y，拨杆端朝 -y）；slots along world y, lever end toward -y
TOASTER_YAW_JITTER_DEG = 8.0  # 偏航抖动幅度（度）
TOASTER_Z = TABLE_Z + 0.0618 * SCALE  # 烤面包机高度（机身底面贴桌）；body bottom on the table
SLOT_X = (-0.042 * SCALE, 0.0503 * SCALE)  # 槽 x 区间（两槽中心位置）
SLOT_Y = (0.0072 * SCALE, 0.0286 * SCALE)  # 每个槽的 |y| 区间（隔板到外壁）；|y| band of each slot (divider .. outer wall)
SLOT_FLOOR_Z = 0.0233 * SCALE  # 槽底高度
RIM_Z = 0.0602 * SCALE  # 槽缘高度
LEVER_JOINT = "joint_5_to_1"  # 拨杆关节名
DIAL_JOINT = "joint_4_to_1"  # 旋钮关节名
LEVER_TRAVEL = 0.054 * SCALE  # 拨杆行程（q 在 [-LEVER_TRAVEL, 0]，0 为抬起）；lever q in [-LEVER_TRAVEL, 0], 0 = up

# Toast (Dexsuite food/toast GLB, centimetres -> metres; 10 x 9.9 x 1.2 cm slab)  # 吐司（GLB 资产，厘米转米；10x9.9x1.2cm 片）
TOAST_SCALE = 0.01  # 吐司缩放（厘米转米）
TOAST_THICKNESS_SCALE = 1.5  # 吐司厚度额外缩放
TOAST_RHO = 350.0  # 吐司密度（kg/m^3，厚片约 42g）；kg/m^3 -> ~42 g with the thicker slice
TOAST_EULER = (0.0, 0.0, 0.0)  # 吐司初始欧拉角
# Scale both the half-thickness and the mesh's off-centre origin in Z.  # 在 Z 方向同时缩放半厚度与网格偏心原点
TOAST_SPAWN_Z = TABLE_Z + (0.004 - 0.0198) * TOAST_THICKNESS_SCALE  # 吐司生成高度（平放时贴桌）
TOAST_XY = (0.45, -0.20)  # 吐司基准 XY
TOAST_BAND_XY = (0.03, 0.04)  # 吐司采样扰动半范围

# Success  # 成功判定参数
# Slot-width variants (2026-10-05, HOIR study): wider COLLISION slot walls in toaster_smeg_<variant>.urdf, the
# visual mesh is unchanged. env kwarg slot_variant (or env var DEXSUITE_TOASTER_SLOT): narrow (the asset's 3.2 cm slot,
# SLOT_Y) | wide_m (4.2 cm) | wide_b (5.4 cm). Owner 2026-10-07: wide_b is the DEFAULT ("default" = wide_b).
# 槽宽变体（2026-10-05 HOIR 研究）：在 toaster_smeg_<variant>.urdf 中加宽碰撞槽壁、视觉网格不变。slot_variant 可选 narrow（3.2cm）/wide_m（4.2cm）/wide_b（5.4cm），默认 wide_b
SLOT_Y_VARIANTS = {"narrow": SLOT_Y, "wide_m": (0.0039 * SCALE, 0.0319 * SCALE), "wide_b": (0.0010 * SCALE, 0.0370 * SCALE)}  # 各槽宽变体的 |y| 区间映射
DEFAULT_SLOT_VARIANT = "wide_b"  # 默认槽宽变体
SLOT_X_MARGIN = 0.01  # 槽 x 方向判定边距
SLOT_Y_MARGIN = 0.005  # 槽 y 方向判定边距
MIN_DEPTH_BELOW_RIM = 0.03  # 吐司需低于槽缘的最小深度
UPRIGHT_MIN_HEIGHT = 0.06  # 吐司立起的最小高度
REST_LIN_V_MAX = 0.05  # 静置最大线速度
LEVER_DOWN_FRAC = 0.8  # 拨杆压下的比例阈值


@register_env("put_bread_toaster")  # 注册环境
class PutBreadToasterEnv(BaseEnv):  # 吐司入烤面包机环境类
    """Stand the toast in a toaster slot and push the lever down."""
    # 类文档字符串：把吐司立进烤面包机槽并压下拨杆

    VIEWER_SHADOWS = False  # 交互视口不显示阴影

    def __init__(self, *, robot, cameras, sim, render_mode: str | None, seed: int | None = None, **scene_kw):  # 构造函数
        self.slot_variant = str(scene_kw.pop("slot_variant", os.environ.get("DEXSUITE_TOASTER_SLOT", DEFAULT_SLOT_VARIANT)))  # 从场景参数或环境变量取槽宽变体
        if self.slot_variant == "default":  # 若为默认标记
            self.slot_variant = DEFAULT_SLOT_VARIANT  # 替换为默认变体名
        if self.slot_variant not in SLOT_Y_VARIANTS:  # 若变体名非法
            raise ValueError(f"slot_variant must be one of {sorted(SLOT_Y_VARIANTS)} (or default = {DEFAULT_SLOT_VARIANT})")  # 抛异常
        self.slot_y = SLOT_Y_VARIANTS[self.slot_variant]  # 取该变体的槽 |y| 区间
        if self.slot_variant != DEFAULT_SLOT_VARIANT:  # 若使用非默认变体
            print(f"[put_bread_toaster] slot_variant={self.slot_variant} slot |y| band {self.slot_y}", flush=True)  # 打印提示信息
        scene_kw.setdefault("rigid_options", gs.options.RigidOptions(noslip_iterations=NOSLIP_ITERATIONS))  # 设置刚体防滑迭代数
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

    def _toaster_file(self) -> str:  # 根据槽宽变体返回对应 URDF 文件路径
        path = Path(get_object_path("kitchen/toaster_smeg"))  # 基础烤面包机资产路径
        if self.slot_variant == "narrow":  # 窄槽变体即原资产
            return str(path)  # 直接返回基础路径
        variant = (path if path.is_dir() else path.parent) / f"toaster_smeg_{self.slot_variant}.urdf"  # 拼接变体文件名
        if not variant.is_file():  # 若变体文件不存在
            raise FileNotFoundError(variant)  # 抛文件不存在异常
        return str(variant)  # 返回变体文件路径

    def _setup_scene(self) -> None:  # 搭建场景：烤面包机与吐司
        self.toaster = self.scene.add_entity(  # 添加烤面包机实体
            gs.morphs.URDF(  # URDF 加载
                file=self._toaster_file(),  # 按变体选择文件
                scale=SCALE,  # 缩放
                fixed=True,  # 固定
                batch_fixed_verts=True,  # 批复位逐环境位姿；per-env poses of this fixed model in batched resets
                pos=(TOASTER_XY[0], TOASTER_XY[1], TOASTER_Z),  # 初始位置
                euler=(0.0, 0.0, TOASTER_YAW_DEG),  # 初始偏航
                default_armature=1e-3,  # 默认阻尼
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self.toast = self.scene.add_entity(  # 添加吐司实体
            gs.morphs.Mesh(  # 网格加载
                file=str(get_object_path("food/toast")),  # 吐司资产路径
                scale=(TOAST_SCALE, TOAST_SCALE, TOAST_SCALE * TOAST_THICKNESS_SCALE),  # 缩放（z 加厚度缩放）
                pos=(TOAST_XY[0], TOAST_XY[1], TOAST_SPAWN_Z),  # 初始位置
                euler=TOAST_EULER,  # 初始欧拉角
                merge_submeshes_for_collision=True,  # 合并子网格用于碰撞
            ),
            material=gs.materials.Rigid(rho=TOAST_RHO),  # 刚体材质（指定密度）
        )

    def _on_episode_start(self, envs_idx) -> None:  # 每回合开始采样
        toaster_pos = sample_around_point_xy(TOASTER_XY, band_xy=TOASTER_BAND_XY, z=TOASTER_Z, env_idx=envs_idx)  # 采样烤面包机位置
        jitter = math.radians(TOASTER_YAW_JITTER_DEG)  # 偏航抖动（弧度）
        yaw0 = math.radians(TOASTER_YAW_DEG)  # 基准偏航（弧度）
        toaster_quat = YawRandomizer(yaw_range=(yaw0 - jitter, yaw0 + jitter)).quat(env_idx=envs_idx)  # 生成带抖动的偏航四元数
        self.toaster.set_pos(toaster_pos, envs_idx=envs_idx)  # 设置烤面包机位置
        self.toaster.set_quat(toaster_quat, envs_idx=envs_idx)  # 设置烤面包机姿态
        set_joint_q(self.toaster, LEVER_JOINT, 0.0, envs_idx)  # 拨杆复位（抬起）
        set_joint_q(self.toaster, DIAL_JOINT, 0.0, envs_idx)  # 旋钮复位

        toast_pos = sample_around_point_xy(TOAST_XY, band_xy=TOAST_BAND_XY, z=TOAST_SPAWN_Z, env_idx=envs_idx)  # 采样吐司位置
        base = tuple(self._toast_base_quat.tolist())  # 取吐司基准四元数转元组
        toast_quat = YawRandomizer().quat(base_quat=base, frame="world", env_idx=envs_idx)  # 生成带随机偏航的吐司姿态
        self.toast.set_pos(toast_pos, envs_idx=envs_idx)  # 设置吐司位置
        self.toast.set_quat(toast_quat, envs_idx=envs_idx)  # 设置吐司姿态

    @property  # 属性装饰器
    def _toast_base_quat(self) -> torch.Tensor:  # 由欧拉角计算吐司基准四元数
        r, p, y = (math.radians(a) for a in TOAST_EULER)  # 三个欧拉角转弧度
        cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)  # 各半角的正余弦
        return torch.tensor(  # 返回四元数张量
            [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy],  # WXYZ 四元数分量
            dtype=torch.float32,  # 浮点类型
            device=self.device,  # 设备
        )

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测
        aabb = self.toast.get_AABB()  # 吐司 AABB
        lo, hi = aabb[..., 0, :], aabb[..., 1, :]  # 下界与上界
        center = 0.5 * (lo + hi)  # 吐司中心
        toaster_pos = self.toaster.get_pos()  # 烤面包机位置
        toaster_quat = self.toaster.get_quat()  # 烤面包机姿态
        local = quat_rotate_inverse_wxyz(toaster_quat, center - toaster_pos)  # 吐司中心转到烤面包机局部坐标
        lever_q = joint_q(self.toaster, LEVER_JOINT)  # 拨杆关节角度
        lever_frac = (-lever_q / LEVER_TRAVEL).clamp(0.0, 1.0)  # 拨杆压下比例（0~1）

        abs_y = local[..., 1].abs()  # 吐司局部 y 的绝对值
        in_xy = (  # 吐司中心 XY 是否在槽范围内
            (local[..., 0] >= SLOT_X[0] - SLOT_X_MARGIN)  # x 下界
            & (local[..., 0] <= SLOT_X[1] + SLOT_X_MARGIN)  # x 上界
            & (abs_y >= self.slot_y[0] - SLOT_Y_MARGIN)  # |y| 下界
            & (abs_y <= self.slot_y[1] + SLOT_Y_MARGIN)  # |y| 上界
        )
        deep = lo[..., 2] <= toaster_pos[..., 2] + RIM_Z - MIN_DEPTH_BELOW_RIM  # 吐司是否插入足够深
        upright = (hi[..., 2] - lo[..., 2]) >= UPRIGHT_MIN_HEIGHT  # 吐司是否立起
        in_slot = (in_xy & deep & upright).to(torch.float32)[..., None]  # 是否在槽内（组合判定）
        return {  # 返回额外观测字典
            "toast_pos": center,  # 吐司中心位置
            "toast_quat": self.toast.get_quat(),  # 吐司四元数
            "toast_vel": self.toast.get_vel(),  # 吐司线速度
            "toast_ang": self.toast.get_ang(),  # 吐司角速度
            "toast_aabb_lo": lo,  # 吐司 AABB 下界
            "toast_aabb_hi": hi,  # 吐司 AABB 上界
            "toast_in_toaster_frame": local,  # 吐司在烤面包机局部坐标
            "toaster_pos": toaster_pos,  # 烤面包机位置
            "toaster_quat": toaster_quat,  # 烤面包机姿态
            "lever_q": lever_q,  # 拨杆角度
            "lever_frac": lever_frac,  # 拨杆压下比例
            "dial_q": joint_q(self.toaster, DIAL_JOINT),  # 旋钮角度
            "toast_in_slot": in_slot,  # 吐司是否在槽内
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定
        other = obs["state"]["other"]  # 额外观测
        in_slot = other["toast_in_slot"][..., 0] > 0.5  # 吐司在槽内
        lever_down = other["lever_frac"][..., 0] >= LEVER_DOWN_FRAC  # 拨杆压到阈值
        still = torch.linalg.norm(other["toast_vel"], dim=-1) < REST_LIN_V_MAX  # 吐司静置
        return in_slot & lever_down & still  # 三者均满足

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定
        return obs["state"]["other"]["toast_pos"][..., 2] < TABLE_Z - 0.1  # 吐司掉落桌面以下
