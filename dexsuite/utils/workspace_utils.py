"""Compute world-frame axis-aligned robot workspaces."""
# 中文释义：计算世界坐标系下的机器人轴对齐工作空间。

from __future__ import annotations  # 启用延迟注解求值

from collections.abc import Sequence  # 序列抽象基类

import genesis as gs  # Genesis 仿真框架
import torch  # PyTorch 张量计算库

from dexsuite.options import ArmOptions, PoseOptions, RobotOptions  # 导入手臂/位姿/机器人配置类
from dexsuite.utils.aabb import AABB  # 导入轴对齐包围盒类
from dexsuite.utils.orientation_utils import rpy_to_quat  # 导入欧拉角转四元数函数

Vec3 = Sequence[float] | torch.Tensor  # 三维向量类型别名


def _aabb_corners(min_pt: Vec3, max_pt: Vec3) -> torch.Tensor:  # 返回 AABB 的 8 个角点
    """Return the 8 CPU corner points of an axis-aligned box."""
    # 中文释义：返回轴对齐包围盒的 8 个 CPU 角点。
    def _to_tensor3(x: Vec3) -> torch.Tensor:  # 内嵌转换函数
        return torch.as_tensor(x, dtype=torch.float32, device="cpu").reshape(3)  # 输入转 (3,) float32 CPU 张量

    lo = _to_tensor3(min_pt)  # 下界角点
    hi = _to_tensor3(max_pt)  # 上界角点

    xs = [lo[0], hi[0]]  # x 坐标取值的两个端点
    ys = [lo[1], hi[1]]  # y 坐标取值的两个端点
    zs = [lo[2], hi[2]]  # z 坐标取值的两个端点

    return torch.tensor(  # 构造 8 个角点张量
        [  # 角点列表开始
            [xs[0], ys[0], zs[0]],  # 角点 0
            [xs[1], ys[0], zs[0]],  # 角点 1
            [xs[0], ys[1], zs[0]],  # 角点 2
            [xs[1], ys[1], zs[0]],  # 角点 3
            [xs[0], ys[0], zs[1]],  # 角点 4
            [xs[1], ys[0], zs[1]],  # 角点 5
            [xs[0], ys[1], zs[1]],  # 角点 6
            [xs[1], ys[1], zs[1]],  # 角点 7
        ],  # 角点列表结束
        dtype=torch.float32,  # 指定 float32 类型
    )  # 角点张量构造结束


def _add_corner_markers(  # 在角点添加球形标记
    scene: gs.Scene,  # 目标场景
    corners: torch.Tensor | Sequence[Sequence[float]],  # 角点坐标
    radius: float = 0.01,  # 标记球半径
) -> list:  # 返回实体列表
    """Add fixed, non-colliding sphere markers at corner points."""
    # 中文释义：在角点处添加固定、无碰撞的球形标记。
    corners_t = torch.as_tensor(corners, dtype=torch.float32, device="cpu").reshape(  # 角点转张量并展平为 (-1,3)
        -1,  # 第一维自动推断
        3,  # 第二维固定为 3
    )  # reshape 结束
    ents = []  # 实体列表
    for p in corners_t:  # 遍历每个角点
        morph = gs.morphs.Sphere(  # 构造球体形态
            pos=(float(p[0]), float(p[1]), float(p[2])),  # 球心位置
            radius=radius,  # 球半径
            fixed=True,  # 固定不动
            visualization=True,  # 仅可视化
            collision=False,  # 不参与碰撞
        )  # 球体形态构造结束
        ent = scene.add_entity(  # 添加到场景
            morph,  # 球体形态
            material=gs.materials.Rigid(gravity_compensation=1.0),  # 完全重力补偿的刚体材质
        )  # 实体添加结束
        ents.append(ent)  # 收集实体
    return ents  # 返回实体列表


def draw_workspace_corners(  # 绘制工作空间角点标记
    scene: gs.Scene,  # 目标场景
    aabb: AABB | None,  # 待绘制的包围盒
    radius: float = 0.01,  # 标记球半径
) -> list:  # 返回标记实体列表
    """Draw visual sphere markers at world-frame AABB corners.

    Args:
        scene: Genesis scene that receives markers.
        aabb: Axis-aligned bounding box to draw.
        radius: Corner marker radius. Defaults to 0.01.
    """
    # 中文释义：在世界系 AABB 角点绘制可视球形标记。
    if aabb is None:  # 无包围盒
        return []  # 返回空列表
    corners = _aabb_corners(aabb.min, aabb.max)  # 计算 8 个角点
    return _add_corner_markers(scene, corners, radius=radius)  # 添加角点标记并返回


def _pose_quat_wxyz(pose: PoseOptions | None) -> tuple[float, float, float, float]:  # 返回位姿的 WXYZ 四元数
    """Return the base quaternion as WXYZ."""
    # 中文释义：返回基座的 WXYZ 四元数。
    if pose is None:  # 无位姿
        return (1.0, 0.0, 0.0, 0.0)  # 返回单位四元数

    if pose.quat is not None:  # 已给定四元数
        w, x, y, z = pose.quat  # 解包分量
        return (float(w), float(x), float(y), float(z))  # 转 float 元组返回

    q = rpy_to_quat(torch.tensor([0.0, 0.0, float(pose.yaw_rad)]))  # 仅由偏航角构造四元数
    return tuple(map(float, q.tolist()))  # 转 float 元组返回


def _arm_world_aabb(  # 计算单臂世界系 AABB
    arm: ArmOptions | None,  # 手臂配置
    pose: PoseOptions | None,  # 基座位姿
    device: torch.device,  # 目标设备
) -> AABB | None:  # 返回 AABB 或 None
    """Compute the world-frame AABB for a single arm, if defined."""
    # 中文释义：若已定义，计算单臂的世界系 AABB。
    if arm is None or arm.workspace is None or pose is None:  # 缺少任一输入
        return None  # 返回 None

    local = AABB.from_lists(arm.workspace.min, arm.workspace.max)  # 由本地工作空间边界构造 AABB
    world = local.transform_by_base(  # 应用基座位姿变换到世界系
        base_pos=pose.pos,  # 基座位置
        base_quat_wxyz=_pose_quat_wxyz(pose),  # 基座四元数
    )  # 基座变换结束
    return AABB.from_tensors(world.min.to(device), world.max.to(device))  # 搬到目标设备并返回


def compute_world_aabb_from_options(  # 构建机器人世界系工作空间
    ro: RobotOptions,  # 机器人配置
    device: torch.device,  # 目标设备
) -> dict[str, AABB | None]:  # 返回工作空间字典
    """Build world-frame workspaces (union + per-arm) for the robot.

        Returns a dict with keys: "union", "left", "right", "overlap".
        For single-arm robots, left/right/overlap are None and union is the
        single workspace. For bimanual robots, union is the box covering both
        arms, and overlap is the intersection (or None if disjoint).

    Args:
        ro: Robot options used to compute workspaces.
        device: Torch device used for tensors.
    """
    # 中文释义：为机器人构建世界系工作空间（并集 + 各臂）。返回含 union/left/right/overlap 键的字典；单臂时 left/right/overlap 为 None；双臂时 union 为覆盖两臂的盒，overlap 为交集。
    if ro.type_of_robot == "bimanual":  # 双臂机器人
        return _compute_bimanual_world_aabbs(ro, device)  # 计算双臂工作空间
    single = _arm_world_aabb(ro.single, ro.layout.single, device)  # 计算单臂工作空间
    return {"union": single, "left": None, "right": None, "overlap": None}  # 返回单臂结果


def _compute_bimanual_world_aabbs(  # 计算双臂工作空间
    ro: RobotOptions,  # 机器人配置
    device: torch.device,  # 目标设备
) -> dict[str, AABB | None]:  # 返回各臂/重叠/并集 AABB
    """Return per-arm, overlap, and union AABBs."""
    # 中文释义：返回各臂、重叠与并集 AABB。
    if ro.type_of_robot != "bimanual":  # 非双臂
        single = _arm_world_aabb(ro.single, ro.layout.single, device)  # 计算单臂
        return {"left": None, "right": None, "overlap": None, "union": single}  # 返回单臂结果
    left = _arm_world_aabb(ro.left, ro.layout.left, device)  # 左臂 AABB
    right = _arm_world_aabb(ro.right, ro.layout.right, device)  # 右臂 AABB

    if left is None and right is None:  # 两臂都无工作空间
        return {"left": None, "right": None, "overlap": None, "union": None}  # 返回全 None
    if left is None:  # 仅右臂
        return {"left": None, "right": right, "overlap": None, "union": right}  # 并集取右臂
    if right is None:  # 仅左臂
        return {"left": left, "right": None, "overlap": None, "union": left}  # 并集取左臂

    union = left.union(right)  # 计算并集
    overlap = left.intersection(right)  # 计算交集
    return {"left": left, "right": right, "overlap": overlap, "union": union}  # 返回完整结果


def outside_aabb(  # 判断位置是否在 AABB 之外
    pos: torch.Tensor,  # 位置张量
    aabb_min: torch.Tensor | Sequence[float],  # AABB 下界
    aabb_max: torch.Tensor | Sequence[float],  # AABB 上界
) -> torch.Tensor:  # 返回布尔张量
    """Return whether positions are outside tensor AABB bounds.

    Args:
        pos: Position tensor with shape (..., 3).
        aabb_min: Minimum AABB boundary with shape (3,).
        aabb_max: Maximum AABB boundary with shape (3,).

    Returns:
        Boolean tensor with shape `pos.shape[:-1]`.
    """
    # 中文释义：返回各位置是否落在张量 AABB 边界之外。
    lo = torch.as_tensor(aabb_min, dtype=pos.dtype, device=pos.device)  # 下界转同 dtype/device
    hi = torch.as_tensor(aabb_max, dtype=pos.dtype, device=pos.device)  # 上界转同 dtype/device
    return torch.any((pos < lo) | (pos > hi), dim=-1)  # 任一坐标越界即为 True
