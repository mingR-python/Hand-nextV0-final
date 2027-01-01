"""Single-arm graffiti environment.

A sheet of white paper lies on the table next to an aerosol can (Artiverse asset). Every episode the
same red stencil outline (``STENCIL_SHAPE``, ``STENCIL_SIZE`` wide, centred on the sheet) is drawn on the
paper as the guide of what to spray; the sheet and the can still move. Pressing the can's head sprays black paint in a
cone; paint that lands on the paper is drawn into its texture over the outline. Success is at least
``STENCIL_SUCCESS`` of the stencil interior painted with at most ``OUTSIDE_MAX`` of the paint mass
outside it.
"""
# 模块文档字符串：单臂喷漆环境；白纸旁有喷漆罐，纸上画有红色模板轮廓作为喷涂引导，压下罐头喷出锥形黑漆，漆落在纸上被画进纹理，成功需模板内部覆盖达标且外部漆量受限

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 数学函数库（弧度、sqrt）

import genesis as gs  # Genesis 物理仿真引擎
import numpy as np  # NumPy 数组计算（模板掩码）
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 解析资产文件路径
from dexsuite.utils.articulation_utils import joint_q, quat_rotate_wxyz, set_joint_dynamics, set_joint_q  # 关节工具
from dexsuite.utils.paint_canvas import PaintCanvas  # 喷漆画布工具
from dexsuite.utils.randomizers import YawRandomizer, sample_around_point_xy  # 随机化工具

SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 2  # 子步数
HORIZON = 600  # 回合最大步数

TABLE_Z = -0.006  # 桌面高度；vention table top (arena shifts the table so its top sits just below z = 0)
NOSLIP_ITERATIONS = 5  # 防滑迭代次数

# Paper (A3, flat on the table)  # 纸（A3，平放桌面）
PAPER_SIZE = (0.42, 0.297)  # 纸尺寸（宽 x 高，米）
PAPER_RES = (384, 512)  # 纸纹理分辨率（行 y，列 x）；rows (y), cols (x)
PAPER_XY = (0.55, -0.02)  # 纸基准 XY
PAPER_BAND_XY = (0.02, 0.03)  # 纸采样扰动半范围
PAPER_Z = TABLE_Z + 0.001  # 纸高度（略高于桌面）
PAPER_RGB = (245, 245, 242)  # 纸底色 RGB
PAINT_RGB = (20, 20, 24)  # 漆颜色 RGB（近黑）

# Can (upright, o 9.6 x 23.7 cm incl. head)  # 喷漆罐（竖直，含喷头约 9.6x23.7cm）
CAN_SCALE = 0.7  # 罐缩放（资产 9.6x19.7cm，0.7 后 6.7x13.8cm 便于单手握持）；asset is 9.6 cm wide x 19.7 cm tall; 0.7 -> 6.7 x 13.8 cm, a one-hand power grasp
CAN_XY = (0.42, -0.32)  # 罐基准 XY
CAN_BAND_XY = (0.02, 0.03)  # 罐采样扰动半范围
CAN_YAW_DEG = 90.0  # 基准偏航（喷嘴即罐 -y 朝世界 +x）；nozzle (can -y) toward world +x
CAN_YAW_JITTER_DEG = 15.0  # 偏航抖动幅度（度）
CAN_Z = TABLE_Z + 0.1185 * CAN_SCALE  # 罐高度（竖直站立）
HEAD_JOINT = "joint_2_to_1"  # 喷头关节名
HEAD_LINK = "link_2_head"  # 喷头连杆名
HEAD_TRAVEL = 0.009 * CAN_SCALE  # 喷头行程（Genesis 随资产缩放棱柱关节限位）；Genesis scales the prismatic limits with the asset
HEAD_STIFFNESS = 200.0  # 喷头回弹刚度（N/m，朝释放位置）；N/m return spring toward the released position
NOZZLE_LOCAL = tuple(CAN_SCALE * v for v in (0.0, -0.0117, 0.104))  # 喷嘴局部坐标（喷头连杆系，喷头网格宽 1.3 倍）；head-link frame; head meshes are 1.3x wider (-0.009 * 1.3)
NOZZLE_DIR_LOCAL = (0.0, -1.0, 0.0)  # 喷嘴方向（局部 -y）

# Spray model  # 喷漆模型
PRESS_ON_FRAC = 0.7  # 判定开始喷漆的喷头压下比例
CONE_HALF_ANGLE = math.radians(4.0)  # 喷锥半角（弧度）
RAYS_PER_STEP = 24  # 每步采样射线数
SPRAY_NEAR = 0.03  # 喷锥近平面
SPRAY_FAR = 0.45  # 喷锥远平面
SPLAT_RADIUS = 0.008  # 漆点半径
SPLAT_STRENGTH = 0.5  # 漆点强度

# Stencil (red guide drawn into the paper texture; ``size`` is the shape's bounding height/width)  # 模板（画进纸纹理的红色引导；size 为形状包围盒高/宽）
STENCIL_SHAPES = ("circle", "square", "triangle", "letter_f")  # 可用的模板形状元组
STENCIL_RGB = (220, 30, 30)  # 模板轮廓颜色（红）
STENCIL_LINE_M = 0.004  # 模板轮廓线宽（米）
STENCIL_SIZE_RANGE = (0.12, 0.18)  # 模板尺寸范围（仅 stencil_pose() 用）；stencil_pose() only; the env uses the fixed stencil below
STENCIL_SHAPE = "circle"  # 每回合固定圆形模板（2026-09-26 前为随机形状/尺寸/位姿）；one fixed stencil every episode (was a random shape/size/pose until 2026-09-26)
STENCIL_SIZE = 0.15  # 模板尺寸
STENCIL_CENTER = (0.0, 0.0)  # 模板中心（纸局部坐标，米）；sheet-local metres
STENCIL_MARGIN = 0.03  # 模板包围盒距纸边缘的最小距离；shape bounding box stays this far from the sheet edges
F_WIDTH = 0.7  # 字母 F 包围宽度 / 尺寸；letter F bounding width / size
F_STROKE = 0.3  # 笔画粗细 / 尺寸（细笔画使 F 的外部漆限制更严）；stroke thickness / size (thin strokes made the outside-paint guard much stricter for the F)

# Success  # 成功判定参数
STENCIL_SUCCESS = 0.6  # 模板内部需涂满的比例；fraction of the stencil interior painted
OUTSIDE_MAX = 0.35  # 允许落在模板外部的漆量比例上限；fraction of the paint mass allowed outside the stencil


def stencil_half_extents(shape: str, size: float) -> tuple[float, float]:  # 计算形状包围盒的半宽（x, y，米）
    """Half-widths (x, y) of the shape's bounding box in metres."""
    # 函数文档字符串：形状包围盒的半宽（x, y，米）
    if shape == "triangle":  # 三角形
        return 0.5 * size, 0.25 * math.sqrt(3.0) * size  # 半宽 x=0.5size，半高 y=0.25*sqrt(3)*size
    if shape == "letter_f":  # 字母 F
        return 0.5 * F_WIDTH * size, 0.5 * size  # 半宽 x=0.5*F_WIDTH*size，半高 y=0.5size
    return 0.5 * size, 0.5 * size  # 圆/方形默认半宽半高均为 0.5size


def stencil_pose(shape: str, u: torch.Tensor) -> tuple[tuple[float, float], float]:  # 由三个均匀随机数映射模板位姿
    """Map three uniform draws to ``((cx, cy), size)`` in sheet-local metres, keeping ``STENCIL_MARGIN`` to the edges."""
    # 函数文档字符串：把三个均匀随机数映射为纸局部坐标下的 ((cx,cy),size)，并保持到纸边缘的 STENCIL_MARGIN
    u0, u1, u2 = (float(v) for v in u.reshape(3))  # 解包三个随机数
    size = STENCIL_SIZE_RANGE[0] + (STENCIL_SIZE_RANGE[1] - STENCIL_SIZE_RANGE[0]) * u0  # 尺寸在范围内线性插值
    hx, hy = stencil_half_extents(shape, size)  # 取半宽半高
    cx = (2.0 * u1 - 1.0) * max(0.5 * PAPER_SIZE[0] - STENCIL_MARGIN - hx, 0.0)  # 中心 x 在可用范围内
    cy = (2.0 * u2 - 1.0) * max(0.5 * PAPER_SIZE[1] - STENCIL_MARGIN - hy, 0.0)  # 中心 y 在可用范围内
    return (cx, cy), size  # 返回中心与尺寸


def stencil_mask(shape: str, center_xy, size: float) -> np.ndarray:  # 生成模板内部布尔掩码
    """Boolean (H, W) interior of ``shape`` on the paper texture, ``center_xy`` in metres from the sheet centre."""
    # 函数文档字符串：纸纹理上形状内部的布尔 (H,W) 掩码，center_xy 为相对纸中心的米制坐标
    H, W = PAPER_RES  # 解包分辨率（行、列）
    x = (np.arange(W) + 0.5) / W * PAPER_SIZE[0] - 0.5 * PAPER_SIZE[0] - float(center_xy[0])  # 各列中心的局部 x 坐标
    y = 0.5 * PAPER_SIZE[1] - (np.arange(H) + 0.5) / H * PAPER_SIZE[1] - float(center_xy[1])  # 各行中心的局部 y（第 0 行为顶部 +y）；row 0 = top (+y)
    X, Y = np.meshgrid(x, y)  # 生成坐标网格
    h = 0.5 * size  # 半尺寸
    if shape == "circle":  # 圆形
        return X**2 + Y**2 <= h**2  # 圆内点
    if shape == "square":  # 方形
        return (np.abs(X) <= h) & (np.abs(Y) <= h)  # 方内点
    if shape == "triangle":  # 三角形（等边，边长 = size，顶点朝上）；equilateral, side = size, apex up
        hy = 0.25 * math.sqrt(3.0) * size  # 三角形半高
        return (Y >= -hy) & (np.abs(X) <= (hy - Y) / math.sqrt(3.0))  # 三角内点
    if shape == "letter_f":  # 字母 F
        hw, t = 0.5 * F_WIDTH * size, F_STROKE * size  # 半宽与笔画粗
        stem = (X >= -hw) & (X <= -hw + t) & (np.abs(Y) <= h)  # 竖笔画
        top = (np.abs(X) <= hw) & (Y >= h - t) & (Y <= h)  # 顶横
        mid = (X >= -hw) & (X <= hw - 0.25 * F_WIDTH * size) & (np.abs(Y) <= 0.5 * t)  # 中横
        return stem | top | mid  # 三部分并集
    raise ValueError(f"unknown stencil shape {shape!r}")  # 未知形状报错


@register_env("spray_graffiti")  # 注册环境
class SprayGraffitiEnv(BaseEnv):  # 喷漆环境类
    """Spray paint from the aerosol can onto the paper."""
    # 类文档字符串：用喷漆罐在纸上喷漆

    VIEWER_SHADOWS = False  # 交互视口不显示阴影

    def __init__(self, *, robot, cameras, sim, render_mode: str | None, seed: int | None = None, **scene_kw):  # 构造函数
        if int(sim.n_envs) != 1:  # 若并行环境数不是 1
            raise ValueError("spray_graffiti paints one shared texture; it supports n_envs=1 only")  # 抛异常（共享纹理只支持单环境）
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

    def _setup_scene(self) -> None:  # 搭建场景：画布与喷漆罐
        self.canvas = PaintCanvas(  # 创建喷漆画布
            self.scene,  # 场景
            size=PAPER_SIZE,  # 画布尺寸
            res=PAPER_RES,  # 纹理分辨率
            base_rgb=PAPER_RGB,  # 底色
            paint_rgb=PAINT_RGB,  # 漆色
            pos=(PAPER_XY[0], PAPER_XY[1], PAPER_Z),  # 画布位置
        )
        self.can = self.scene.add_entity(  # 添加喷漆罐实体
            gs.morphs.URDF(  # URDF 加载
                file=str(get_object_path("tools/aerosol_can")),  # 喷漆罐资产路径
                scale=CAN_SCALE,  # 缩放
                fixed=False,  # 非固定
                pos=(CAN_XY[0], CAN_XY[1], CAN_Z),  # 初始位置
                default_armature=1e-3,  # 默认阻尼
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self._spray_active = False  # 当前是否正在喷漆
        self._last_hit_xy = torch.zeros(2)  # 上次漆点落点 XY
        self._stencil_id = 0  # 模板形状索引
        self._stencil_center = torch.zeros(2)  # 模板中心
        self._stencil_size = 0.0  # 模板尺寸

    def _on_episode_start(self, envs_idx) -> None:  # 每回合开始采样
        paper_pos = sample_around_point_xy(PAPER_XY, band_xy=PAPER_BAND_XY, z=PAPER_Z, env_idx=envs_idx)  # 采样纸位置
        self.canvas.entity.set_pos(paper_pos, envs_idx=envs_idx)  # 设置画布实体位置
        can_pos = sample_around_point_xy(CAN_XY, band_xy=CAN_BAND_XY, z=CAN_Z, env_idx=envs_idx)  # 采样罐位置
        self.can.set_pos(can_pos, envs_idx=envs_idx)  # 设置罐位置
        yaw0, jitter = math.radians(CAN_YAW_DEG), math.radians(CAN_YAW_JITTER_DEG)  # 基准偏航与抖动转弧度
        self.can.set_quat(YawRandomizer(yaw_range=(yaw0 - jitter, yaw0 + jitter)).quat(env_idx=envs_idx), envs_idx=envs_idx)  # 设置罐偏航姿态
        set_joint_q(self.can, HEAD_JOINT, 0.0, envs_idx)  # 喷头关节复位
        set_joint_dynamics(self.can, HEAD_JOINT, stiffness=HEAD_STIFFNESS)  # 设置喷头关节刚度
        self._stencil_id = STENCIL_SHAPES.index(STENCIL_SHAPE)  # 取固定模板形状索引
        center, size = STENCIL_CENTER, STENCIL_SIZE  # 取固定模板中心与尺寸
        self._stencil_center = torch.tensor(center, dtype=torch.float32)  # 模板中心转张量
        self._stencil_size = size  # 保存模板尺寸
        self.canvas.set_stencil(  # 在画布上设置模板轮廓
            stencil_mask(STENCIL_SHAPES[self._stencil_id], center, size), outline_rgb=STENCIL_RGB, outline_m=STENCIL_LINE_M  # 生成掩码并指定轮廓颜色与线宽
        )
        self.canvas.reset()  # 重置画布纹理
        self._spray_active = False  # 重置喷漆状态
        self._last_hit_xy = torch.zeros(2)  # 重置上次落点

    def _nozzle(self) -> tuple[torch.Tensor, torch.Tensor]:  # 计算喷嘴世界位置与方向
        head = self.can.get_link(HEAD_LINK)  # 获取喷头连杆
        pos, quat = head.get_pos(), head.get_quat()  # 喷头位置与姿态
        local = torch.tensor(NOZZLE_LOCAL, dtype=pos.dtype, device=pos.device).expand_as(pos)  # 喷嘴局部坐标扩成与 pos 同形状
        dir_local = torch.tensor(NOZZLE_DIR_LOCAL, dtype=pos.dtype, device=pos.device).expand_as(pos)  # 喷嘴局部方向扩成同形状
        return pos + quat_rotate_wxyz(quat, local), quat_rotate_wxyz(quat, dir_local)  # 返回世界位置与世界方向

    def _step(self) -> None:  # 每个控制步更新喷漆逻辑
        press = float(joint_q(self.can, HEAD_JOINT).reshape(-1)[0]) / HEAD_TRAVEL  # 喷头压下比例
        self._spray_active = press >= PRESS_ON_FRAC  # 是否达到喷漆阈值
        if not self._spray_active:  # 未喷漆
            return  # 直接返回
        origin, direction = self._nozzle()  # 取喷嘴位置与方向
        uv, pts = self.canvas.spray_hits(  # 计算喷锥命中点
            origin, direction, half_angle_rad=CONE_HALF_ANGLE, n_rays=RAYS_PER_STEP, near=SPRAY_NEAR, far=SPRAY_FAR  # 传入锥角、射线数、近远平面
        )
        if uv.shape[0]:  # 若有命中
            self.canvas.splat(uv, SPLAT_RADIUS, SPLAT_STRENGTH)  # 在画布上绘制漆点
            self.canvas.upload(pts)  # 上传命中点（调试显示）
            self._last_hit_xy = torch.as_tensor(pts[:, :2].mean(axis=0), dtype=torch.float32)  # 记录命中点均值 XY

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测
        head_q = joint_q(self.can, HEAD_JOINT)  # 喷头关节角度
        nozzle_pos, nozzle_dir = self._nozzle()  # 喷嘴位置与方向
        coverage = torch.full_like(head_q, self.canvas.coverage())  # 总覆盖率（与 head_q 同形状）
        paper_pos = self.canvas.entity.get_pos()  # 纸位置
        return {  # 返回额外观测字典
            "can_pos": self.can.get_pos(),  # 罐位置
            "can_quat": self.can.get_quat(),  # 罐姿态
            "can_vel": self.can.get_vel(),  # 罐线速度
            "head_q": head_q,  # 喷头角度
            "press_frac": (head_q / HEAD_TRAVEL).clamp(0.0, 1.0),  # 喷头压下比例
            "nozzle_pos": nozzle_pos,  # 喷嘴位置
            "nozzle_dir": nozzle_dir,  # 喷嘴方向
            "spray_active": torch.full_like(head_q, float(self._spray_active)),  # 是否喷漆（本步物理前决定）；decided before this step's physics
            "paint_debug_spheres": torch.full_like(head_q, float(self.canvas.uses_debug)),  # 是否显示调试球
            "spray_hit_xy": self._last_hit_xy.to(head_q.device).expand(*head_q.shape[:-1], 2),  # 上次喷漆命中 XY
            "paint_coverage": coverage,  # 总覆盖率
            "paper_pos": paper_pos,  # 纸位置
            "paper_quat": self.canvas.entity.get_quat(),  # 纸姿态
            "stencil_id": torch.full_like(head_q, float(self._stencil_id)),  # 模板形状索引
            "stencil_center_xy": paper_pos[..., :2] + self._stencil_center.to(paper_pos.device),  # 模板中心世界 XY
            "stencil_size": torch.full_like(head_q, self._stencil_size),  # 模板尺寸
            "stencil_coverage": torch.full_like(head_q, self.canvas.coverage(region="inside")),  # 模板内部覆盖率
            "paint_outside_frac": torch.full_like(head_q, self.canvas.coverage(region="outside")),  # 模板外部漆量比例
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定
        other = obs["state"]["other"]  # 额外观测
        filled = other["stencil_coverage"][..., 0] >= STENCIL_SUCCESS  # 模板内部覆盖达标
        clean = other["paint_outside_frac"][..., 0] <= OUTSIDE_MAX  # 外部漆量不超标
        return filled & clean  # 两者均满足

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定
        return obs["state"]["other"]["can_pos"][..., 2] < TABLE_Z - 0.1  # 喷漆罐掉落桌面以下
