"""Joint helpers for articulated props (URDF entities with revolute/prismatic joints).

All functions address one joint by name and work for a single env (``envs_idx=None``) or a
subset of a batched scene. Positions are returned with a trailing joint axis, ``(1,)`` for a
single env and ``(B, 1)`` batched, so they drop straight into ``_get_extra_obs``.
"""
# 中文释义：面向关节化道具（含旋转/移动关节的 URDF 实体）的关节辅助函数。所有函数按名称定位单个关节，可作用于单环境或批量场景子集；位置返回带尾部关节轴，单环境为 (1,)，批量为 (B, 1)。

from __future__ import annotations  # 启用延迟注解求值

from collections.abc import Sequence  # 序列抽象基类，用于类型注解

import torch  # PyTorch 张量计算库


def joint_dof(entity, joint_name: str) -> int:  # 返回单自由度关节索引
    """Return the entity-local dof index of a 1-dof joint."""
    # 中文释义：返回单自由度关节在实体内的本地自由度索引。
    joint = entity.get_joint(joint_name)  # 按名称获取关节对象
    dofs = list(joint.dofs_idx_local)  # 取出该关节的本地自由度索引列表
    if len(dofs) != 1:  # 若自由度数量不为 1
        raise ValueError(f"joint {joint_name!r} has {len(dofs)} dofs; expected 1")  # 报错提示期望单自由度
    return int(dofs[0])  # 返回唯一的自由度索引


def joint_q(entity, joint_name: str, envs_idx=None) -> torch.Tensor:  # 读取关节位置
    """Joint position, shape ``(1,)`` (single env) or ``(B, 1)``."""
    # 中文释义：读取关节位置，单环境为 (1,)，批量为 (B, 1)。
    return entity.get_dofs_position(dofs_idx_local=[joint_dof(entity, joint_name)], envs_idx=envs_idx)  # 按本地自由度索引取位置


def joint_qd(entity, joint_name: str, envs_idx=None) -> torch.Tensor:  # 读取关节速度
    """Joint velocity, shape ``(1,)`` (single env) or ``(B, 1)``."""
    # 中文释义：读取关节速度，单环境为 (1,)，批量为 (B, 1)。
    return entity.get_dofs_velocity(dofs_idx_local=[joint_dof(entity, joint_name)], envs_idx=envs_idx)  # 按本地自由度索引取速度


def set_joint_q(entity, joint_name: str, q: float | torch.Tensor, envs_idx=None, *, zero_velocity: bool = True) -> None:  # 设置关节位置
    """Set one joint's position (and by default zero every velocity of the entity)."""
    # 中文释义：设置单个关节位置（默认同时清零实体所有速度）。
    dof = [joint_dof(entity, joint_name)]  # 取得关节自由度索引列表
    value = torch.as_tensor(q, dtype=torch.float32).reshape(-1, 1)  # 目标值转 float32 并整理为 (N,1)
    n_envs = int(entity.solver.n_envs)  # 读取仿真环境数
    if n_envs == 0:  # 若为单环境（n_envs 为 0 表示未批量化）
        value = value.reshape(1)  # 展平为 1 维
    else:  # 批量化场景
        n = n_envs if envs_idx is None else int(torch.as_tensor(envs_idx).numel())  # 确定目标环境数量
        value = value.expand(n, 1) if value.shape[0] == 1 else value  # 单值则广播到 n 个环境
    entity.set_dofs_position(value, dofs_idx_local=dof, envs_idx=envs_idx, zero_velocity=zero_velocity)  # 写入关节位置


def set_joint_dynamics(  # 设置单个关节被动动力学
    entity,  # 实体对象
    joint_name: str,  # 关节名称
    *,  # 以下为仅关键字参数
    damping: float | None = None,  # 阻尼系数
    friction: float | None = None,  # 摩擦损耗
    stiffness: float | None = None,  # 刚度
    armature: float | None = None,  # 电枢惯量
) -> None:  # 无返回值
    """Post-build passive dynamics for one joint (values in SI, per Genesis conventions)."""
    # 中文释义：构建后为单个关节设置被动动力学参数（按 Genesis 惯例使用国际单位制）。
    dof = [joint_dof(entity, joint_name)]  # 取得关节自由度索引列表
    if damping is not None:  # 若指定阻尼
        entity.set_dofs_damping(torch.tensor([float(damping)]), dofs_idx_local=dof)  # 设置阻尼
    if friction is not None:  # 若指定摩擦损耗
        entity.set_dofs_frictionloss(torch.tensor([float(friction)]), dofs_idx_local=dof)  # 设置摩擦损耗
    if stiffness is not None:  # 若指定刚度
        entity.set_dofs_stiffness(torch.tensor([float(stiffness)]), dofs_idx_local=dof)  # 设置刚度
    if armature is not None:  # 若指定电枢惯量
        entity.set_dofs_armature(torch.tensor([float(armature)]), dofs_idx_local=dof)  # 设置电枢惯量


def set_joint_force(entity, joint_name: str, force: float, envs_idx=None) -> None:  # 施加关节电机力
    """Apply a motor force/torque on one joint (clamped to the URDF effort).

    Genesis keeps the control force on every substep until it is overwritten or ``scene.reset()``
    runs; call :func:`clear_joint_force` to release it.
    """
    # 中文释义：在单个关节上施加电机力/力矩（会被限制到 URDF 努力上限）。Genesis 在每个子步保持该控制力，直到被覆盖或 scene.reset()；可调用 clear_joint_force 释放。
    dof = [joint_dof(entity, joint_name)]  # 取得关节自由度索引列表
    value = torch.tensor([float(force)])  # 力值转单元素张量
    n_envs = int(entity.solver.n_envs)  # 读取仿真环境数
    if n_envs > 0:  # 批量化场景
        n = n_envs if envs_idx is None else int(torch.as_tensor(envs_idx).numel())  # 确定目标环境数量
        value = value.reshape(1, 1).expand(n, 1)  # 扩展为 (n,1) 张量
    entity.control_dofs_force(value, dofs_idx_local=dof, envs_idx=envs_idx)  # 施加关节控制力


def clear_joint_force(entity, joint_name: str, envs_idx=None) -> None:  # 清除关节电机力
    """Release a force applied with :func:`set_joint_force`."""
    # 中文释义：释放通过 set_joint_force 施加的力。
    set_joint_force(entity, joint_name, 0.0, envs_idx)  # 以零力覆盖以清除


def quat_rotate_inverse_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:  # 世界系向量逆旋转到本体系
    """Rotate world vectors ``v`` into the frame with orientation ``q`` (wxyz); broadcasts over leading dims."""
    # 中文释义：把世界系向量 v 旋转到以 q（wxyz 四元数）为姿态的坐标系；沿前导维度广播。
    w, x, y, z = q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4]  # 拆分四元数各分量并保留末维
    qv = torch.cat([x, y, z], dim=-1)  # 拼接得到四元数向量部分 (..., 3)
    # v' = v - 2w (qv x v) + 2 (qv x (qv x v))  # 逆旋转（共轭旋转）公式
    c1 = torch.cross(qv, v, dim=-1)  # 第一次叉积 qv × v
    c2 = torch.cross(qv, c1, dim=-1)  # 第二次叉积 qv × (qv × v)
    return v - 2.0 * w * c1 + 2.0 * c2  # 按公式组合得到旋转后向量


def quat_rotate_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:  # 本体系向量旋转到世界系
    """Rotate frame vectors ``v`` into the world with orientation ``q`` (wxyz)."""
    # 中文释义：把本体系向量 v 按姿态 q 旋转到世界系。
    w, x, y, z = q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4]  # 拆分四元数各分量并保留末维
    qv = torch.cat([x, y, z], dim=-1)  # 拼接得到四元数向量部分 (..., 3)
    c1 = torch.cross(qv, v, dim=-1)  # 第一次叉积 qv × v
    c2 = torch.cross(qv, c1, dim=-1)  # 第二次叉积 qv × (qv × v)
    return v + 2.0 * w * c1 + 2.0 * c2  # 按公式组合得到世界系向量


def point_in_box(p_local: torch.Tensor, lo: Sequence[float], hi: Sequence[float]) -> torch.Tensor:  # 判断点是否在盒内
    """Elementwise AABB containment of local points ``(..., 3)`` -> bool ``(...)``."""
    # 中文释义：逐点判断本地点 (..., 3) 是否落在轴对齐包围盒内，返回 bool (...)。
    lo_t = torch.as_tensor(lo, dtype=p_local.dtype, device=p_local.device)  # 下界转与输入同 dtype/device 的张量
    hi_t = torch.as_tensor(hi, dtype=p_local.dtype, device=p_local.device)  # 上界转与输入同 dtype/device 的张量
    return ((p_local >= lo_t) & (p_local <= hi_t)).all(dim=-1)  # 判断三个坐标均在上、下界之内
