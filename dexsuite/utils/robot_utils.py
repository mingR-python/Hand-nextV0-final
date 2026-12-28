"""Robot-facing utility functions (Genesis integration).

This module contains helpers that depend on Genesis (genesis), such as morph
construction and querying link poses. Keep imports from this module explicit to
avoid pulling heavy dependencies into lightweight contexts.
"""
# 中文释义：面向机器人的工具函数（Genesis 集成）。本模块包含依赖 Genesis 的辅助函数，如形态构建与连杆位姿查询；请显式导入以避免把重依赖带入轻量上下文。

from __future__ import annotations  # 启用延迟注解求值

import genesis as gs  # Genesis 仿真框架
import torch  # PyTorch 张量计算库

from dexsuite.core.components.base import RigidBodyModel  # 导入刚体模型基类
from dexsuite.core.components.mount import GripperMount  # 导入夹爪安装件类
from dexsuite.utils.globals import get_device  # 导入全局设备获取函数
from dexsuite.utils.orientation_utils import (  # 导入方向转换函数
    quat_mul_wxyz_torch,  # 四元数乘法
    quat_to_rotmat_wxyz_torch,  # 四元数转旋转矩阵
    rpy_to_quat_wxyz_torch,  # 欧拉角转四元数
)  # 方向转换函数导入结束


def _to_constructor_value(x):  # 张量转构造函数可用的纯 Python 值
    # 把 torch 张量转为可传给形态构造函数的纯 Python 列表
    if isinstance(x, torch.Tensor):  # 若为张量
        return x.detach().cpu().to(dtype=torch.float32).tolist()  # 分离梯度、搬到 CPU、转 float32 再转列表
    return x  # 非张量原样返回


def create_mount_morph(  # 创建夹爪安装件形态
    mount: GripperMount,  # 安装件配置
) -> gs.morphs.Cylinder | gs.morphs.Box | None:  # 返回圆柱/盒形态或 None
    """Create a Genesis morphology for a gripper mount.

    Based on the mount's type, this function constructs either a Cylinder
    or a Box morphology. If the mount type is 'invisible', it returns None.

    Args:
        mount: The GripperMount configuration object.

    Returns:
        A Genesis Cylinder or Box morph, or None if the mount is invisible.

    Raises:
        ValueError: If the mount_type is unknown.
    """
    # 中文释义：为夹爪安装件创建 Genesis 形态（圆柱或盒）；不可见类型返回 None，未知类型报错。
    if mount.mount_type == "invisible":  # 不可见安装件
        return None  # 返回 None

    pos_value = _to_constructor_value(mount.mount_pos)  # 安装位置转构造值
    quat_value = _to_constructor_value(mount.mount_quat)  # 安装四元数转构造值

    if mount.mount_type == "cylinder":  # 圆柱形安装件
        visualization = bool(mount.geometry.get("visualization", True))  # 是否可视化
        collision = bool(mount.geometry.get("collision", True))  # 是否参与碰撞
        fixed = bool(mount.geometry.get("fixed", True))  # 是否固定
        return gs.morphs.Cylinder(  # 构造圆柱形态
            pos=pos_value,  # 位置
            quat=quat_value,  # 姿态
            radius=mount.geometry["radius"],  # 半径
            height=mount.geometry["height"],  # 高度
            visualization=visualization,  # 可视化开关
            collision=collision,  # 碰撞开关
            fixed=fixed,  # 固定开关
            batch_fixed_verts=True,  # 批量固定顶点
        )  # 圆柱形态构造结束

    if mount.mount_type == "box":  # 盒形安装件
        sx, sy, sz = mount.geometry["size"]  # 解包盒尺寸
        visualization = bool(mount.geometry.get("visualization", True))  # 是否可视化
        collision = bool(mount.geometry.get("collision", True))  # 是否参与碰撞
        fixed = bool(mount.geometry.get("fixed", True))  # 是否固定
        return gs.morphs.Box(  # 构造盒形态
            pos=pos_value,  # 位置
            quat=quat_value,  # 姿态
            size=(sx, sy, sz),  # 尺寸
            visualization=visualization,  # 可视化开关
            collision=collision,  # 碰撞开关
            fixed=fixed,  # 固定开关
            batch_fixed_verts=True,  # 批量固定顶点
        )  # 盒形态构造结束
    raise ValueError(f"Unknown mount type: '{mount.mount_type}'")  # 未知类型报错


def rpy_to_quat(rpy: torch.Tensor) -> torch.Tensor:  # 欧拉角转 WXYZ 四元数
    """Convert roll, pitch, and yaw angles to a WXYZ quaternion.

    Args:
        rpy: A tensor of shape (..., 3) representing [roll, pitch, yaw] in radians.

    Returns:
        A tensor of shape (..., 4) representing quaternions in (w, x, y, z)
            order.
    """
    # 中文释义：把横滚/俯仰/偏航角转为 WXYZ 四元数。
    return rpy_to_quat_wxyz_torch(rpy).to(get_device(), dtype=torch.float32)  # 转换并搬到全局设备


def get_robot_morph(  # 由机器人模型创建形态
    robot_model: RigidBodyModel,  # 机器人模型
    **kwargs,  # 透传的构造参数
) -> gs.morphs.URDF | gs.morphs.MJCF:  # 返回 URDF 或 MJCF 形态
    """Create a Genesis morphology from a robot model.

    Args:
        robot_model: The RigidBodyModel instance defining the robot.
        kwargs: Additional keyword arguments passed to the morphology constructor (for example, base position pos, orientation quat).

    Returns:
        A Genesis MJCF or URDF morph instance.

    Raises:
        ValueError: If the model file extension is not supported (.xml or .urdf).
    """
    # 中文释义：由机器人模型创建 Genesis 形态（MJCF 或 URDF）；模型扩展名不支持则报错。
    if "pos" in kwargs and isinstance(kwargs["pos"], torch.Tensor):  # pos 参数为张量
        kwargs["pos"] = _to_constructor_value(kwargs["pos"])  # 转构造值
    if "quat" in kwargs and isinstance(kwargs["quat"], torch.Tensor):  # quat 参数为张量
        kwargs["quat"] = _to_constructor_value(kwargs["quat"])  # 转构造值

    robot_morph = None  # 初始化形态变量
    if robot_model.model_path.endswith(".xml"):  # MJCF 模型
        batch_fixed_verts = getattr(robot_model, "batch_fixed_verts", None)  # 读取批量固定顶点属性
        if batch_fixed_verts is not None and "batch_fixed_verts" not in kwargs:  # 属性存在且未在 kwargs 中
            kwargs["batch_fixed_verts"] = bool(batch_fixed_verts)  # 写入 kwargs
        robot_morph = gs.morphs.MJCF(file=robot_model.model_path, **kwargs)  # 构造 MJCF 形态
    elif robot_model.model_path.endswith(".urdf") or robot_model.model_path.endswith(  # URDF 模型（含大写后缀）
        ".URDF",  # 大写扩展名
    ):  # 条件结束
        merge_fixed_links = getattr(robot_model, "merge_fixed_links", True)  # 是否合并固定连杆
        links_to_keep = getattr(robot_model, "links_to_keep", ())  # 需保留的连杆
        recompute_inertia = getattr(robot_model, "recompute_inertia", False)  # 是否重算惯量
        fixed_base = getattr(robot_model, "fixed_base", True)  # 是否固定基座
        robot_morph = gs.morphs.URDF(  # 构造 URDF 形态
            file=robot_model.model_path,  # 模型文件
            fixed=fixed_base,  # 固定基座
            merge_fixed_links=merge_fixed_links,  # 合并固定连杆
            links_to_keep=links_to_keep,  # 保留连杆
            recompute_inertia=recompute_inertia,  # 重算惯量
            **kwargs,  # 透传其余参数
        )  # URDF 形态构造结束
    else:  # 不支持的扩展名
        raise ValueError("The model file is not supported")  # 抛值错误
    return robot_morph  # 返回形态


def link_entities(  # 构建前挂接两个实体
    parent_entity,  # 父实体
    child_entity,  # 子实体
    parent_link_name: str = "",  # 父连杆名
    child_link_name: str = "",  # 子连杆名
) -> None:  # 无返回值
    """Attach one Genesis entity to another before the scene is built.

    Args:
        parent_entity: Entity providing the parent link.
        child_entity: Entity whose baselink will be attached.
        parent_link_name: Optional parent-link name. Empty selects the entity default.
        child_link_name: Optional child-link name. Must resolve to the child baselink.

    Raises:
        RuntimeError: If either entity is already built, the child cannot be
            attached, or Genesis attach fails.
    """
    # 中文释义：在场景构建前把一个 Genesis 实体挂接到另一个实体上。
    if getattr(parent_entity, "is_built", False) or getattr(child_entity, "is_built", False):  # 任一实体已构建
        raise RuntimeError("link_entities only supports pre-build Genesis attach().")  # 报错

    if not hasattr(child_entity, "attach"):  # 子实体无 attach 方法
        raise RuntimeError("Child entity does not expose Genesis attach().")  # 报错

    parent_link = parent_entity.get_link(parent_link_name)  # 取父连杆
    base_link = child_entity.links[0]  # 子实体基连杆
    requested_child = base_link if not child_link_name else child_entity.get_link(child_link_name)  # 取请求的子连杆

    if requested_child.idx != base_link.idx:  # 请求的子连杆不是基连杆
        raise RuntimeError(  # 报错
            "Child link must be the entity baselink for Genesis attach(). "  # 错误说明前半
            f"requested={requested_child.name!r}, baselink={base_link.name!r}.",  # 错误说明后半
        )  # 异常构造结束

    try:  # 尝试挂接
        child_entity.attach(  # 调用 attach
            parent_entity,  # 父实体
            parent_link_name=parent_link_name or None,  # 父连杆名（空则 None）
        )  # attach 调用结束
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:  # 挂接失败
        raise RuntimeError(  # 抛运行时错误
            "Genesis attach failed while linking entities. "  # 错误说明前半
            f"parent_link={parent_link.name!r}, child_link={requested_child.name!r}.",  # 错误说明后半
        ) from exc  # 异常构造结束并链式抛出

def get_end_effector_pose(  # 计算末端执行器位姿
    entity,  # 实体
    link_idx: int,  # 连杆索引
    qpos: torch.Tensor,  # 关节位置
) -> tuple[torch.Tensor, torch.Tensor]:  # 返回 (位置, 姿态)
    """Compute forward kinematics for a given joint configuration.

    Args:
        entity: Genesis entity implementing forward_kinematics.
        link_idx: Link index local to entity.
        qpos: Joint positions with shape (dof,) or (B, dof).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: (pos, quat) with shapes (3,) or (B, 3)
        and (4,) or (B, 4) respectively.
    """
    # 中文释义：对给定关节构型计算正运动学。
    pos, quat = entity.forward_kinematics(  # 调用正运动学
        qpos=qpos.contiguous(),  # 关节位置转连续内存
        links_idx_local=[link_idx],  # 目标连杆本地索引
    )  # 正运动学调用结束
    pos = pos.contiguous()  # 位置转连续内存
    quat = quat.contiguous()  # 姿态转连续内存
    return pos, quat  # 返回位姿


def get_tool_center_point_pose(  # 获取工具中心点世界位姿
    robot,  # 机器人实例
) -> tuple[torch.Tensor, torch.Tensor]:  # 返回 (位置, 姿态)
    """Return the world pose of the tool center point.

    This is computed from the gripper root-link pose and the static local TCP
    offset stored on the robot. No fake rigid anchor is created.

    Args:
        robot: The robot instance (e.g., IntegratedRobot, ModularRobot).

    Returns:
        A tuple containing:
            - pos: Position tensor of shape (batch_size, 3).
            - quat: Quaternion tensor (w, x, y, z) of shape (batch_size, 4).
    """
    # 中文释义：返回工具中心点（TCP）的世界位姿，由夹爪根连杆位姿与机器人上存储的静态本地 TCP 偏移计算，不创建假的刚性锚点。
    link = robot.hand_ent.get_link(robot.gripper.root_link)  # 取夹爪根连杆
    pos = link.get_pos()  # 连杆世界位置
    quat = link.get_quat()  # 连杆世界姿态

    tcp_local_pos = getattr(robot, "_tcp_local_pos", None)  # 读取本地 TCP 位置偏移
    tcp_local_quat = getattr(robot, "_tcp_local_quat", None)  # 读取本地 TCP 姿态偏移
    if tcp_local_pos is None or tcp_local_quat is None:  # 未存储偏移
        return pos, quat  # 直接返回连杆位姿

    world_offset = torch.matmul(  # 本地偏移旋转到世界系
        quat_to_rotmat_wxyz_torch(quat),  # 姿态转旋转矩阵
        tcp_local_pos.unsqueeze(-1),  # 本地位置偏移转列向量
    ).squeeze(-1)  # 去掉多余维度
    tcp_pos = pos + world_offset  # 计算 TCP 世界位置
    tcp_quat = quat_mul_wxyz_torch(quat, tcp_local_quat)  # 计算 TCP 世界姿态
    return tcp_pos, tcp_quat  # 返回 TCP 位姿


def attach_tcp_anchor(robot, visualize: bool = True) -> None:  # 存储夹爪本地 TCP 位姿
    """Stores the gripper-local TCP pose on the robot.

    Args:
        robot: The robot instance. Expected attributes: gripper and device.
        visualize: Unused for physics. Kept for API compatibility.
    """
    # 中文释义：把夹爪本地 TCP 位姿存储到机器人上。
    del visualize  # 该参数仅用于 API 兼容，物理上不使用
    tcp_pose = getattr(robot.gripper, "tcp_pose", None)  # 读取夹爪 TCP 位姿
    if tcp_pose is None:  # 未配置 TCP
        robot._tcp_local_pos = None  # 置空本地位置
        robot._tcp_local_quat = None  # 置空本地姿态
        return  # 返回

    dev = robot.device  # 取机器人设备
    tcp = torch.as_tensor(tcp_pose, dtype=torch.float32, device=dev)  # TCP 位姿转张量
    robot._tcp_local_pos = tcp[:3].contiguous()  # 前 3 维为本地位置
    robot._tcp_local_quat = rpy_to_quat(tcp[3:]).contiguous()  # 后 3 维欧拉角转四元数为本地姿态
