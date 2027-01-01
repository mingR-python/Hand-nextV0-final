"""Convert rotations using the WXYZ quaternion convention.

Torch helpers preserve input devices and use radians for roll, pitch, and yaw. Non-torch convenience wrappers create tensors on the global DexSuite device.
"""
# 中文释义：使用 WXYZ 四元数约定进行旋转转换。torch 辅助函数保留输入设备并以弧度表示横滚/俯仰/偏航；非 torch 便捷包装在全局 DexSuite 设备上创建张量。

from __future__ import annotations  # 启用延迟注解求值

import torch  # PyTorch 张量计算库

from dexsuite.utils.globals import get_device  # 导入全局设备获取函数


def _as_float32(x: torch.Tensor) -> torch.Tensor:  # 保持设备转为 float32
    """Return x as float32 without changing its device."""
    # 中文释义：在不改变设备的前提下把 x 转为 float32。
    return x.to(dtype=torch.float32)  # 转 float32 并返回


def quat_normalize_torch(q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:  # 四元数归一化
    """Normalize quaternions along the last dimension.

    Args:
        q: Quaternion tensor with shape (..., 4) in (w, x, y, z) order.
        eps: Small constant added to the norm for numerical stability.

    Returns:
        torch.Tensor: Normalized quaternion tensor with shape (..., 4).
    """
    # 中文释义：沿最后一维归一化四元数。
    q = _as_float32(q)  # 转 float32
    return q / (q.norm(dim=-1, keepdim=True) + float(eps))  # 除以模长（加小量防除零）


def quat_mul_wxyz_torch(q_b: torch.Tensor, q_a: torch.Tensor) -> torch.Tensor:  # WXYZ 四元数乘法
    """Multiply quaternions in WXYZ convention.

    Computes the Hamilton product q = q_b ⊗ q_a, which corresponds to applying
    rotation q_a first, followed by rotation q_b.

    Args:
        q_b: Quaternion(s) with shape (..., 4) in (w, x, y, z) order.
        q_a: Quaternion(s) with shape (..., 4) in (w, x, y, z) order.

    Returns:
        torch.Tensor: Product quaternion(s) with shape (..., 4).
    """
    # 中文释义：按 WXYZ 约定做四元数乘法，计算哈密顿积 q = q_b ⊗ q_a（先施加 q_a 再 q_b）。
    q_b, q_a = torch.broadcast_tensors(_as_float32(q_b), _as_float32(q_a))  # 转 float32 并广播对齐形状
    w_b, x_b, y_b, z_b = q_b.unbind(-1)  # 拆分 q_b 各分量
    w_a, x_a, y_a, z_a = q_a.unbind(-1)  # 拆分 q_a 各分量
    return torch.stack(  # 按分量堆叠得到乘积四元数
        (  # 四个分量组成元组
            w_b * w_a - x_b * x_a - y_b * y_a - z_b * z_a,  # 标量部 w
            w_b * x_a + x_b * w_a + y_b * z_a - z_b * y_a,  # 向量部 x
            w_b * y_a - x_b * z_a + y_b * w_a + z_b * x_a,  # 向量部 y
            w_b * z_a + x_b * y_a - y_b * x_a + z_b * w_a,  # 向量部 z
        ),  # 分量元组结束
        dim=-1,  # 沿最后一维堆叠
    )  # 堆叠结束


def rpy_to_quat_wxyz_torch(rpy: torch.Tensor) -> torch.Tensor:  # 欧拉角转 WXYZ 四元数
    """Convert roll/pitch/yaw to a quaternion (WXYZ).

    The convention used is extrinsic X-Y-Z rotations:
        - roll about +X
        - pitch about +Y
        - yaw about +Z

    Args:
        rpy: Tensor of angles in radians with shape (..., 3) as [roll, pitch, yaw].

    Returns:
        torch.Tensor: Quaternion(s) with shape (..., 4) in (w, x, y, z) order.
    """
    # 中文释义：把欧拉角（外旋 X-Y-Z：绕 +X 横滚、+Y 俯仰、+Z 偏航）转为 WXYZ 四元数。
    rpy = _as_float32(rpy)  # 转 float32
    half = 0.5 * rpy  # 各角一半
    cr, cp, cy = (  # 三个半角的余弦
        torch.cos(half[..., 0]),  # cos(roll/2)，横滚角半角的余弦
        torch.cos(half[..., 1]),  # cos(pitch/2)，俯仰角半角的余弦
        torch.cos(half[..., 2]),  # cos(yaw/2)，偏航角半角的余弦
    )  # 余弦元组赋值结束
    sr, sp, sy = (  # 三个半角的正弦
        torch.sin(half[..., 0]),  # sin(roll/2)，横滚角半角的正弦
        torch.sin(half[..., 1]),  # sin(pitch/2)，俯仰角半角的正弦
        torch.sin(half[..., 2]),  # sin(yaw/2)，偏航角半角的正弦
    )  # 正弦元组赋值结束
    return torch.stack(  # 堆叠得到四元数
        (  # 四个分量组成元组
            cr * cp * cy + sr * sp * sy,  # w，四元数实部
            sr * cp * cy - cr * sp * sy,  # x，四元数 x 分量
            cr * sp * cy + sr * cp * sy,  # y，四元数 y 分量
            cr * cp * sy - sr * sp * cy,  # z，四元数 z 分量
        ),  # 分量元组结束
        dim=-1,  # 沿最后一维堆叠
    )  # 堆叠结束


def yaw_quat_wxyz_torch(yaw: torch.Tensor) -> torch.Tensor:  # 构造纯偏航四元数
    """Create a quaternion (WXYZ) representing a pure yaw about +Z.

    Args:
        yaw: Angle(s) in radians with shape (...) or (...,).

    Returns:
        torch.Tensor: Quaternion(s) with shape (..., 4) in (w, x, y, z) order.
    """
    # 中文释义：构造表示绕 +Z 纯偏航旋转的 WXYZ 四元数。
    yaw = _as_float32(yaw)  # 转 float32
    half = 0.5 * yaw  # 偏航角一半
    zeros = torch.zeros_like(half)  # 与 half 同形的零张量
    return torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)  # 堆叠 [cos, 0, 0, sin]


def quat_to_rpy_wxyz_torch(q: torch.Tensor) -> torch.Tensor:  # WXYZ 四元数转欧拉角
    """Convert a quaternion (WXYZ) to roll/pitch/yaw.

    Args:
        q: Quaternion tensor with shape (..., 4) in (w, x, y, z) order.

    Returns:
        torch.Tensor: RPY angles in radians with shape (..., 3) as [roll, pitch, yaw].
    """
    # 中文释义：把 WXYZ 四元数转为横滚/俯仰/偏航角。
    q = quat_normalize_torch(q)  # 先归一化四元数
    w, x, y, z = q.unbind(-1)  # 拆分各分量
    t2 = torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0)  # 计算并夹紧 pitch 的正弦项
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))  # 计算横滚角
    pitch = torch.asin(t2)  # 计算俯仰角
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))  # 计算偏航角
    return torch.stack((roll, pitch, yaw), dim=-1)  # 堆叠为 [roll, pitch, yaw]


def quat_to_rpy(quat: torch.Tensor) -> torch.Tensor:  # 全局设备上的四元数转欧拉角
    """Convenience wrapper: convert WXYZ quaternion to RPY on the global device.

    This mirrors the legacy helper previously exposed via dexsuite.utils.

    Args:
        quat: Quaternion(s) on any device with shape (..., 4).

    Returns:
        torch.Tensor: RPY angles in radians on get_device() with dtype float32.
    """
    # 中文释义：便捷包装：在全局设备上把 WXYZ 四元数转为 RPY。
    return quat_to_rpy_wxyz_torch(quat.to(device=get_device(), dtype=torch.float32))  # 搬到全局设备后转换


def quat_to_rotmat_wxyz_torch(q: torch.Tensor) -> torch.Tensor:  # WXYZ 四元数转旋转矩阵
    """Convert a quaternion (WXYZ) to a rotation matrix.

    Args:
        q: Quaternion tensor with shape (..., 4) in (w, x, y, z) order.

    Returns:
        torch.Tensor: Rotation matrix with shape (..., 3, 3).
    """
    # 中文释义：把 WXYZ 四元数转为旋转矩阵。
    q = quat_normalize_torch(q)  # 先归一化四元数
    w, x, y, z = q.unbind(-1)  # 拆分各分量
    ww, xx, yy, zz = w * w, x * x, y * y, z * z  # 各分量平方
    r00 = ww + xx - yy - zz  # 矩阵元素 (0,0)
    r01 = 2.0 * (x * y - w * z)  # 矩阵元素 (0,1)
    r02 = 2.0 * (x * z + w * y)  # 矩阵元素 (0,2)
    r10 = 2.0 * (x * y + w * z)  # 矩阵元素 (1,0)
    r11 = ww - xx + yy - zz  # 矩阵元素 (1,1)
    r12 = 2.0 * (y * z - w * x)  # 矩阵元素 (1,2)
    r20 = 2.0 * (x * z - w * y)  # 矩阵元素 (2,0)
    r21 = 2.0 * (y * z + w * x)  # 矩阵元素 (2,1)
    r22 = ww - xx - yy + zz  # 矩阵元素 (2,2)
    return torch.stack(  # 组装旋转矩阵
        (  # 三行组成元组
            torch.stack((r00, r01, r02), dim=-1),  # 第一行
            torch.stack((r10, r11, r12), dim=-1),  # 第二行
            torch.stack((r20, r21, r22), dim=-1),  # 第三行
        ),  # 行元组结束
        dim=-2,  # 沿倒数第二维堆叠成 (..., 3, 3)
    )  # 堆叠结束


def rpy_to_quat(rpy: torch.Tensor) -> torch.Tensor:  # 全局设备上的欧拉角转四元数
    """Convenience wrapper: convert RPY to WXYZ quaternion on the global device.

    This mirrors the legacy helper previously exposed via dexsuite.utils.

    Args:
        rpy: Tensor of angles in radians with shape (..., 3).

    Returns:
        torch.Tensor: Quaternion(s) on get_device() with dtype float32.
    """
    # 中文释义：便捷包装：在全局设备上把 RPY 转为 WXYZ 四元数。
    return rpy_to_quat_wxyz_torch(rpy.to(device=get_device(), dtype=torch.float32))  # 搬到全局设备后转换
