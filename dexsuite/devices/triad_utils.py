"""OpenVR helpers for Vive controllers and trackers.

This module is adapted from common OpenVR "triad" utilities and provides helper
classes and math utilities for reading poses from SteamVR devices.

The openvr dependency is optional. Importing this module succeeds even when
openvr is not installed; however, attempting to instantiate triad_openvr or
call OpenVR-specific functions will raise a RuntimeError with instructions.
"""
# 中文释义：Vive 控制器与追踪器的 OpenVR 辅助工具。本模块改编自常见的 OpenVR "triad" 工具，
# 提供用于从 SteamVR 设备读取位姿的辅助类与数学工具。openvr 依赖是可选的——即使未安装也能导入本模块，
# 但尝试实例化 triad_openvr 或调用 OpenVR 专属函数时会抛出带说明的 RuntimeError。

from __future__ import annotations  # 启用延迟注解求值

import json  # JSON 解析，用于读取设备配置文件
import math  # 数学函数，用于三角函数与开方
import sys  # 系统模块，用于 stdout 输出
import time  # 时间模块，用于采样与时间戳
from functools import cache  # 缓存装饰器，用于缓存设备序列号

import numpy as np  # 数值计算库

try:  # 尝试导入 openvr
    import openvr  # type: ignore
except Exception as _e:  # pragma: no cover
    # 导入失败置 None 并记录错误
    openvr = None  # type: ignore[assignment]
    _OPENVR_IMPORT_ERROR: Exception | None = _e  # 保存导入错误
else:  # pragma: no cover
    # 导入成功清空错误
    _OPENVR_IMPORT_ERROR = None


def _require_openvr():  # pragma: no cover
    # 确保 openvr 可用，否则抛错
    if openvr is None:  # 未安装
        raise RuntimeError(  # 抛错并给出安装提示
            "Vive device support requires 'openvr' (pip install openvr) and a working "
            "SteamVR installation.",
        ) from _OPENVR_IMPORT_ERROR
    return openvr  # 返回 openvr 模块


class TriadLocalPose:
    """Helper utilities for working with local poses and rotations.

    This class contains only static helper methods for converting between
    rotation representations (matrices, Euler angles, quaternions),
    computing distances/angles between rotations, and extracting pose
    information from devices that expose different pose formats.

    All methods are @staticmethod and operate on numpy arrays or numeric
    scalars. No instance state is stored.
    """
    # 中文释义：处理局部位姿与旋转的辅助工具类。仅含静态方法，用于旋转表示（矩阵、欧拉角、四元数）之间的转换、
    # 旋转间距离/角度计算，以及从暴露不同位姿格式的设备中提取位姿信息。所有方法均为 @staticmethod，
    # 操作 numpy 数组或数值标量，不保存实例状态。

    @staticmethod
    def orthonormalize(R: np.ndarray) -> np.ndarray:
        """Project a 3x3 matrix to the nearest proper rotation matrix.

        This uses Singular Value Decomposition (SVD) to compute the closest
        orthonormal matrix with determinant +1 (a proper rotation).

        Args:
            R: A 3x3 (or shape-compatible) array representing a rotation-like
                matrix.

        Returns:
            A 3x3 numpy.ndarray representing a proper rotation matrix.
        """
        # 中文释义：把 3x3 矩阵投影为最近的真旋转矩阵。使用 SVD 求行列式为 +1 的最接近正交矩阵。
        U, S, Vt = np.linalg.svd(R)  # 对 R 做奇异值分解
        R_hat = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt  # 用行列式修正构造正交化旋转矩阵
        return R_hat  # 返回正交化结果

    @staticmethod
    def euler_rpy_from_R_zyx(R: np.ndarray):
        """Extract roll, pitch, yaw from a rotation matrix (ZYX order).

        The function assumes the intrinsic ZYX Tait-Bryan rotation sequence
        and returns the angles in radians in the order (roll, pitch, yaw).

        Args:
            R: A 3x3 rotation matrix.

        Returns:
            A tuple (roll, pitch, yaw) in radians.
        """
        # 中文释义：从旋转矩阵（ZYX 顺序）提取 roll/pitch/yaw。假设内旋 ZYX 泰特-布莱恩顺序，
        # 以弧度返回 (roll, pitch, yaw)。
        v = -R[2, 0]  # 取 -R[2,0] 作为 pitch 的正弦值来源
        v = float(np.clip(v, -1.0, 1.0))  # 裁剪到 [-1,1] 避免数值越界
        pitch = math.asin(v)  # 计算 pitch
        if abs(v) < 0.999999:  # 非万向节锁情况
            roll = math.atan2(R[2, 1], R[2, 2])  # 计算 roll
            yaw = math.atan2(R[1, 0], R[0, 0])  # 计算 yaw
        else:  # 万向节锁退化情况
            roll = 0.0  # roll 置 0
            yaw = math.atan2(-R[0, 1], R[1, 1])  # 用其他元素计算 yaw
        return roll, pitch, yaw  # 返回三元组

    @staticmethod
    def R_from_euler_zyx(roll, pitch, yaw):
        """Build a 3x3 rotation matrix from ZYX (roll, pitch, yaw) angles.

        Args:
            roll: Rotation about X axis in radians.
            pitch: Rotation about Y axis in radians.
            yaw: Rotation about Z axis in radians.

        Returns:
            A 3x3 numpy.ndarray representing the rotation.
        """
        # 中文释义：由 ZYX 顺序的 roll/pitch/yaw（弧度）构建 3x3 旋转矩阵。
        cx, sx = math.cos(roll), math.sin(roll)  # roll 的余弦与正弦
        cy, sy = math.cos(pitch), math.sin(pitch)  # pitch 的余弦与正弦
        cz, sz = math.cos(yaw), math.sin(yaw)  # yaw 的余弦与正弦
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])  # 绕 Z 旋转矩阵
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])  # 绕 Y 旋转矩阵
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])  # 绕 X 旋转矩阵
        return Rz @ Ry @ Rx  # 按 ZYX 顺序合成并返回

    @staticmethod
    def R_from_quat_wxyz(w, x, y, z):
        """Convert a quaternion (w, x, y, z) into a 3x3 rotation matrix.

        The quaternion will be normalized before conversion; if the quaternion
        has zero norm the identity matrix is returned.

        Args:
            w, x, y, z: Quaternion components.

        Returns:
            A 3x3 numpy.ndarray rotation matrix.
        """
        # 中文释义：把四元数 (w,x,y,z) 转为 3x3 旋转矩阵。转换前会归一化；若四元数范数为零则返回单位阵。
        n = math.sqrt(w * w + x * x + y * y + z * z)  # 计算四元数范数
        if n == 0.0:  # 范数为零
            return np.eye(3)  # 返回单位矩阵
        w, x, y, z = w / n, x / n, y / n, z / n  # 归一化四元数
        xx, yy, zz = x * x, y * y, z * z  # 各分量平方
        xy, xz, yz = x * y, x * z, y * z  # 交叉乘积
        wx, wy, wz = w * x, w * y, w * z  # 标量乘分量
        R = np.array(  # 按四元数转旋转矩阵公式构造矩阵
            [
                [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],  # 第一行
                [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],  # 第二行
                [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],  # 第三行
            ],
            dtype=float,  # 浮点类型
        )
        return R  # 返回旋转矩阵

    @staticmethod
    def quat_wxyz_from_R(R: np.ndarray) -> tuple[float, float, float, float]:
        """Convert a 3x3 rotation matrix to a quaternion (w, x, y, z).

        The algorithm is numerically stable and handles different diagonal
        dominance cases. The returned quaternion is normalized and the scalar
        part w is made non-negative to reduce sign ambiguity.

        Args:
            R: A 3x3 rotation matrix (array-like).

        Returns:
            A tuple (w, x, y, z) of floats representing the quaternion.
        """
        # 中文释义：把 3x3 旋转矩阵转为四元数 (w,x,y,z)。算法数值稳定并处理不同对角占优情况；
        # 返回的四元数已归一化，标量部分 w 置为非负以降低符号歧义。
        # Ensure 3x3：确保输入为 3x3
        R = np.asarray(R, dtype=float)  # 转为浮点数组
        m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]  # 取第一行三元素
        m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]  # 取第二行三元素
        m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]  # 取第三行三元素
        tr = m00 + m11 + m22  # 计算矩阵迹

        if tr > 0.0:  # 迹为正（对角占优）
            S = math.sqrt(max(tr + 1.0, 0.0)) * 2.0  # 计算中间量 S
            w = 0.25 * S  # 计算 w
            x = (m21 - m12) / S  # 计算 x
            y = (m02 - m20) / S  # 计算 y
            z = (m10 - m01) / S  # 计算 z
        elif (m00 > m11) and (m00 > m22):  # m00 对角占优
            S = math.sqrt(max(1.0 + m00 - m11 - m22, 0.0)) * 2.0  # 计算 S
            w = (m21 - m12) / S  # 计算 w
            x = 0.25 * S  # 计算 x
            y = (m01 + m10) / S  # 计算 y
            z = (m02 + m20) / S  # 计算 z
        elif m11 > m22:  # m11 对角占优
            S = math.sqrt(max(1.0 - m00 + m11 - m22, 0.0)) * 2.0  # 计算 S
            w = (m02 - m20) / S  # 计算 w
            x = (m01 + m10) / S  # 计算 x
            y = 0.25 * S  # 计算 y
            z = (m12 + m21) / S  # 计算 z
        else:  # m22 对角占优
            S = math.sqrt(max(1.0 - m00 - m11 + m22, 0.0)) * 2.0  # 计算 S
            w = (m10 - m01) / S  # 计算 w
            x = (m02 + m20) / S  # 计算 x
            y = (m12 + m21) / S  # 计算 y
            z = 0.25 * S  # 计算 z

        # Normalize and make sign consistent：归一化并统一符号
        norm = math.sqrt(w * w + x * x + y * y + z * z)  # 计算范数
        if norm > 0:  # 范数非零
            w, x, y, z = w / norm, x / norm, y / norm, z / norm  # 归一化
        if w < 0.0:  # optional: keep w >= 0 to avoid sign flips：若 w 为负则整体取反
            w, x, y, z = -w, -x, -y, -z  # 取反保持 w>=0

        return float(w), float(x), float(y), float(z)  # 返回四元数元组

    @staticmethod
    def _angle_between_R(Ra: np.ndarray, Rb: np.ndarray) -> float:
        """Compute the smallest rotation angle between two rotation matrices.

        The angle returned is in radians and lies in [0, pi]. It is computed
        from the relative rotation Ra.T @ Rb using the trace formula.

        Args:
            Ra: A 3x3 rotation matrix.
            Rb: A 3x3 rotation matrix.

        Returns:
            The rotation angle (float, radians) between Ra and Rb.
        """
        # 中文释义：计算两个旋转矩阵之间的最小旋转角（弧度，[0, pi]），由相对旋转 Ra.T@Rb 用迹公式求得。
        Rrel = Ra.T @ Rb  # 相对旋转矩阵
        c = (np.trace(Rrel) - 1.0) * 0.5  # 由迹计算旋转角余弦
        c = float(np.clip(c, -1.0, 1.0))  # 裁剪到 [-1,1]
        return math.acos(c)  # 返回旋转角

    @staticmethod
    def try_matrix(dev):
        """Try to obtain a device pose as (R, p) from a 3x4 matrix.

        The function checks whether the given device exposes a
        get_pose_matrix method. If present and returns a valid 3x4 matrix
        (or flat array of length 12), the rotation matrix R (3x3) and
        translation vector p (3,) are returned.

        Args:
            dev: Device-like object that may implement get_pose_matrix().

        Returns:
            A tuple (R, p) where R is a 3x3 numpy array and p is a length-3
            numpy array, or None if the pose is not available or invalid.
        """
        # 中文释义：尝试以 (R,p) 形式从 3x4 矩阵获取设备位姿。若设备有 get_pose_matrix 且返回有效 3x4 矩阵
        # （或长度为 12 的扁平数组），则返回旋转矩阵 R(3x3) 与平移向量 p(3,)；否则返回 None。
        if not hasattr(dev, "get_pose_matrix"):  # 无 get_pose_matrix 方法
            return None  # 返回 None
        M = dev.get_pose_matrix()  # 获取矩阵
        if M is None:  # 为空
            return None  # 返回 None
        M = np.asarray(M, dtype=float)  # 转浮点数组
        if M.size == 12 and M.shape != (3, 4):  # 扁平 12 元素
            M = M.reshape(3, 4)  # 重塑为 3x4
        if M.shape == (3, 4):  # 形状正确
            R = M[:, :3]  # 取旋转部分
            p = M[:, 3]  # 取平移部分
            return R, p  # 返回 (R,p)
        return None  # 否则返回 None

    @staticmethod
    def try_quat(dev):
        """Try to obtain a device pose encoded as a quaternion and position.

        The function looks for a get_pose_quaternion() method on the device.
        Depending on the returned layout it will extract position and
        quaternion components and convert the quaternion to a rotation
        matrix.

        Args:
            dev: Device-like object that may implement get_pose_quaternion().

        Returns:
            A tuple (R, p) where R is a 3x3 numpy array and p is a length-3
            numpy array, or None if the pose is not available or malformed.
        """
        # 中文释义：尝试获取以四元数+位置编码的设备位姿。查找 get_pose_quaternion() 方法，
        # 依据返回布局提取位置与四元数分量，并将四元数转为旋转矩阵；无效则返回 None。
        if not hasattr(dev, "get_pose_quaternion"):  # 无该方法
            return None  # 返回 None
        q = dev.get_pose_quaternion()  # 获取四元数位姿
        if q is None:  # 为空
            return None  # 返回 None
        q = list(q)  # 转列表

        if len(q) >= 7:  # 长度至少 7（位置 3 + 四元数 4）
            first_three = q[0:3]  # 前 3 项（位置）
            rest = q[3:7]  # 后 4 项（四元数）
            if all(np.isfinite(first_three)) and all(np.isfinite(rest)):  # 均为有限数
                x, y, z = (  # 解包位置
                    float(first_three[0]),  # x
                    float(first_three[1]),  # y
                    float(first_three[2]),  # z
                )
                w, qx, qy, qz = (  # 解包四元数
                    float(rest[0]),  # w
                    float(rest[1]),  # qx
                    float(rest[2]),  # qy
                    float(rest[3]),  # qz
                )
                R = TriadLocalPose.R_from_quat_wxyz(w, qx, qy, qz)  # 四元数转旋转矩阵
                p = np.array([x, y, z], dtype=float)  # 构造平移向量
                return R, p  # 返回 (R,p)
        if len(q) == 4:  # 仅四元数无位置
            return None  # 返回 None
        return None  # 返回 None

    @staticmethod
    def try_euler(dev):
        """Try to obtain a device pose provided as Euler angles plus position.

        The function expects get_pose_euler() to return an iterable with at
        least six finite numbers: x, y, z, yaw, pitch, roll (degrees). Yaw,
        pitch and roll are converted to radians and composed into a rotation
        matrix using ZYX order.

        Args:
            dev: Device-like object that may implement get_pose_euler().

        Returns:
            A tuple (R, p) where R is a 3x3 numpy array and p is a length-3
            numpy array, or None if the pose is not available or malformed.
        """
        # 中文释义：尝试获取以欧拉角+位置提供的设备位姿。期望 get_pose_euler() 返回至少 6 个有限数：
        # x,y,z,yaw,pitch,roll（角度）；yaw/pitch/roll 转弧度后按 ZYX 顺序合成旋转矩阵。
        if not hasattr(dev, "get_pose_euler"):  # 无该方法
            return None  # 返回 None
        e = dev.get_pose_euler()  # 获取欧拉角位姿
        if e is None:  # 为空
            return None  # 返回 None
        e = list(e)  # 转列表
        if len(e) >= 6 and all(np.isfinite(ei) for ei in e[:6]):  # 长度足够且前 6 项有限
            x, y, z = float(e[0]), float(e[1]), float(e[2])  # 解包位置
            yaw, pitch, roll = map(float, e[3:6])  # 解包 yaw/pitch/roll（角度）
            roll_r, pitch_r, yaw_r = (  # 转为弧度
                math.radians(roll),  # roll 弧度
                math.radians(pitch),  # pitch 弧度
                math.radians(yaw),  # yaw 弧度
            )
            R = TriadLocalPose.R_from_euler_zyx(roll_r, pitch_r, yaw_r)  # 由欧拉角构造旋转矩阵
            p = np.array([x, y, z], dtype=float)  # 构造平移向量
            return R, p  # 返回 (R,p)
        return None  # 返回 None

    @staticmethod
    def read_pose(dev, source="auto"):
        """Read a device pose using the requested source format.

        Args:
            dev: Device-like object offering one or more pose query methods.
            source: One of {"matrix", "quat", "euler", "auto"}. When
                "auto" the function will prefer quaternion-based reading and
                fall back where appropriate.

        Returns:
            A tuple (R, p) where R is 3x3 numpy array and p is length-3
            numpy array, or None if no valid pose could be read.
        """
        # 中文释义：按请求的源格式读取设备位姿。source 取 {"matrix","quat","euler","auto"}，
        # "auto" 时优先四元数读取并适当回退；返回 (R,p) 或 None。
        if source == "matrix":  # 矩阵源
            return TriadLocalPose.try_matrix(dev)  # 尝试矩阵读取
        if source == "quat":  # 四元数源
            return TriadLocalPose.try_quat(dev)  # 尝试四元数读取
        if source == "euler":  # 欧拉角源
            return TriadLocalPose.try_euler(dev)  # 尝试欧拉角读取
        # Default fallback：默认回退
        return TriadLocalPose.try_quat(dev)  # 回退为四元数读取


# Function to print out text but instead of starting a new line it will overwrite the existing line
# 中文释义：下面的函数把文本输出到 stdout 并通过覆盖当前行（而非换行）来刷新显示。
def update_text(txt):
    """Write text to stdout by overwriting the current line.

    This is a convenience helper for showing a progress-like message on a
    single terminal line.

    Args:
        txt: Text to display (string).
    """
    # 中文释义：把文本写到 stdout 并覆盖当前行，用于在单行上显示类进度消息。
    sys.stdout.write("\r" + txt)  # 回到行首并写入文本
    sys.stdout.flush()  # 刷新输出缓冲


# Convert the standard 3x4 position/rotation matrix to a x,y,z location and the appropriate Euler angles (in degrees)
# 中文释义：把标准 3x4 位姿/旋转矩阵转为 x,y,z 位置与对应欧拉角（度）。
def convert_to_euler(pose_mat):
    """Convert a 3x4 pose matrix to position and Euler angles (degrees).

    The input is assumed to be a 3x4 matrix where the left 3x3 block is a
    rotation matrix and the rightmost column is a translation vector. The
    returned Euler angles follow a yaw/pitch/roll convention and are
    expressed in degrees.

    Args:
        pose_mat: 3x4 array-like pose matrix.

    Returns:
        A list [x, y, z, yaw, pitch, roll] where position is in the same
        units as the input matrix and angles are in degrees.
    """
    # 中文释义：把 3x4 位姿矩阵转为位置与欧拉角（度）。输入左 3x3 块为旋转矩阵、最右列为平移向量；
    # 返回 [x,y,z,yaw,pitch,roll]，角度为度。
    yaw = 180 / math.pi * math.atan2(pose_mat[1][0], pose_mat[0][0])  # 计算 yaw（度）
    pitch = 180 / math.pi * math.atan2(pose_mat[2][0], pose_mat[0][0])  # 计算 pitch（度）
    roll = 180 / math.pi * math.atan2(pose_mat[2][1], pose_mat[2][2])  # 计算 roll（度）
    x = pose_mat[0][3]  # 取 x
    y = pose_mat[1][3]  # 取 y
    z = pose_mat[2][3]  # 取 z
    return [x, y, z, yaw, pitch, roll]  # 返回结果列表


# Convert the standard 3x4 position/rotation matrix to a x,y,z location and the appropriate Quaternion
# 中文释义：把标准 3x4 位姿/旋转矩阵转为 x,y,z 位置与对应四元数。
def convert_to_quaternion(pose_mat):
    """Convert a 3x4 pose matrix to position and quaternion (w, x, y, z).

    Uses the conventional conversion from a rotation matrix to a quaternion
    and extracts the translation from the rightmost column of the 3x4
    matrix. The algorithm guards the square-root input with abs() to avoid
    spurious complex results due to rounding.

    Args:
        pose_mat: 3x4 array-like pose matrix.

    Returns:
        A list [x, y, z, r_w, r_x, r_y, r_z] where (r_w, r_x, r_y, r_z)
        is the quaternion and x,y,z the translation.
    """
    # 中文释义：把 3x4 位姿矩阵转为位置与四元数 (w,x,y,z)。用常规旋转矩阵转四元数方法，
    # 并用 abs() 保护开方输入以避免舍入误差产生复数；返回 [x,y,z,r_w,r_x,r_y,r_z]。
    # Per issue #2, adding a abs() so that sqrt only results in real numbers
    # Adding a small epsilon to avoid zero division errors
    # 中文释义：按 issue #2 加 abs() 使 sqrt 只产生实数；加小 epsilon 避免除零。
    epsilon = 1e-8  # 小量，防除零

    r_w = math.sqrt(abs(1 + pose_mat[0][0] + pose_mat[1][1] + pose_mat[2][2])) / 2  # 计算四元数 w
    r_x = (pose_mat[2][1] - pose_mat[1][2]) / (4 * (r_w + epsilon))  # 计算四元数 x
    r_y = (pose_mat[0][2] - pose_mat[2][0]) / (4 * (r_w + epsilon))  # 计算四元数 y
    r_z = (pose_mat[1][0] - pose_mat[0][1]) / (4 * (r_w + epsilon))  # 计算四元数 z

    x = pose_mat[0][3]  # 取 x
    y = pose_mat[1][3]  # 取 y
    z = pose_mat[2][3]  # 取 z
    return [x, y, z, r_w, r_x, r_y, r_z]  # 返回结果列表


# 下面是另一版 convert_to_quaternion 的注释掉实现（保留原样）。
# def convert_to_quaternion(pose_mat):
#     """Stable conversion of a 3x4 pose matrix to [x,y,z,qw,qx,qy,qz]."""
#     M = np.asarray(pose_mat, dtype=float)
#     if M.size == 12 and M.shape != (3, 4):
#         M = M.reshape(3, 4)
#     R = M[:, :3]
#     t = M[:, 3]
#     # Make sure R is a proper rotation before extracting the quaternion
#     R = TriadLocalPose.orthonormalize(R)
#     qw, qx, qy, qz = TriadLocalPose.quat_wxyz_from_R(R)
#     return [float(t[0]), float(t[1]), float(t[2]), float(qw), float(qx), float(qy), float(qz)]


# Define a class to make it easy to append pose matricies and convert to both Euler and Quaternion for plotting
# 中文释义：定义类以便于追加位姿矩阵并同时转换为欧拉角与四元数用于绘图。
class pose_sample_buffer:
    """Buffer for accumulating pose samples and converted representations.

    The buffer stores timestamps, Cartesian positions, Euler angles (deg),
    and quaternion components for each appended 3x4 pose matrix. It is a
    minimal container useful for plotting or lightweight logging.
    """
    # 中文释义：位姿样本累积缓冲区。为每个追加的 3x4 位姿矩阵存储时间戳、笛卡尔位置、
    # 欧拉角（度）与四元数分量，是适用于绘图或轻量日志的最小容器。

    def __init__(self):
        # 初始化缓冲区各列表
        self.i = 0  # 样本计数器
        self.index = []  # 索引列表
        self.time = []  # 时间戳列表
        self.x = []  # x 坐标列表
        self.y = []  # y 坐标列表
        self.z = []  # z 坐标列表
        self.yaw = []  # yaw 列表
        self.pitch = []  # pitch 列表
        self.roll = []  # roll 列表
        self.r_w = []  # 四元数 w 列表
        self.r_x = []  # 四元数 x 列表
        self.r_y = []  # 四元数 y 列表
        self.r_z = []  # 四元数 z 列表

    def append(self, pose_mat, t):
        """Append a pose matrix sample to the buffer.

        The provided pose matrix is expected to be a 3x4 array-like object. A
        conversion to Euler angles (degrees) and quaternion components is
        performed and stored alongside the supplied timestamp.

        Args:
            pose_mat: 3x4 array-like pose matrix.
            t: Timestamp (float) associated with the sample.
        """
        # 中文释义：向缓冲区追加一个位姿矩阵样本，转换欧拉角（度）与四元数分量并连同时间戳一并存储。
        self.time.append(t)  # 追加时间戳
        self.x.append(pose_mat[0][3])  # 追加 x
        self.y.append(pose_mat[1][3])  # 追加 y
        self.z.append(pose_mat[2][3])  # 追加 z
        self.yaw.append(180 / math.pi * math.atan(pose_mat[1][0] / pose_mat[0][0]))  # 追加 yaw（度）
        self.pitch.append(  # 追加 pitch（度）
            180
            / math.pi
            * math.atan(
                -1
                * pose_mat[2][0]
                / math.sqrt(pow(pose_mat[2][1], 2) + math.pow(pose_mat[2][2], 2)),
            ),
        )
        self.roll.append(180 / math.pi * math.atan(pose_mat[2][1] / pose_mat[2][2]))  # 追加 roll（度）
        r_w = math.sqrt(abs(1 + pose_mat[0][0] + pose_mat[1][1] + pose_mat[2][2])) / 2  # 计算四元数 w
        self.r_w.append(r_w)  # 追加 w
        self.r_x.append((pose_mat[2][1] - pose_mat[1][2]) / (4 * r_w))  # 追加 x
        self.r_y.append((pose_mat[0][2] - pose_mat[2][0]) / (4 * r_w))  # 追加 y
        self.r_z.append((pose_mat[1][0] - pose_mat[0][1]) / (4 * r_w))  # 追加 z


def get_pose(vr_obj):
    """Query OpenVR for the current device-to-absolute tracking poses.

    Args:
        vr_obj: The OpenVR system/VR interface instance (typically returned
            by openvr.init()).

    Returns:
        The list/array returned by OpenVR containing pose objects for all
        tracked devices.
    """
    # 中文释义：查询 OpenVR 获取当前设备到绝对跟踪坐标系的位姿。返回 OpenVR 提供的包含所有被追踪设备位姿对象的列表/数组。
    ov = _require_openvr()  # 确保 openvr 可用
    return vr_obj.getDeviceToAbsoluteTrackingPose(  # 调用并返回绝对跟踪位姿
        ov.TrackingUniverseStanding,  # 使用站立式跟踪坐标系
        0,  # 起始设备索引
        ov.k_unMaxTrackedDeviceCount,  # 最大设备数
    )


class vr_tracked_device:
    """Representation of a tracked OpenVR device with convenience helpers.

    This lightweight wrapper stores the OpenVR instance, the tracked device
    index and its high-level device class. It offers methods to query
    serial/model/battery properties and to read current pose/state in a
    few common formats.
    """
    # 中文释义：被追踪 OpenVR 设备的表示与便捷辅助。轻量封装保存 OpenVR 实例、设备索引与高层设备类别，
    # 提供查询序列号/型号/电量属性及读取当前位姿/状态（几种常见格式）的方法。

    def __init__(self, vr_obj, index, device_class):
        # 初始化：保存 OpenVR 实例、设备索引与设备类别
        self.device_class = device_class  # 设备类别
        self.index = index  # 设备索引
        self.vr = vr_obj  # OpenVR 实例

    @cache
    def get_serial(self):
        """Return the serial number string for this tracked device.

        The result is cached to avoid repeated property lookups.

        Returns:
            A bytes or str object as returned by OpenVR for the serial.
        """
        # 中文释义：返回该设备的序列号字符串，结果被缓存以避免重复属性查询。
        return self.vr.getStringTrackedDeviceProperty(  # 查询并返回序列号
            self.index,  # 设备索引
            openvr.Prop_SerialNumber_String,  # 序列号属性
        )

    def get_model(self):
        """Return the model number/name property for this tracked device.

        Returns:
            A bytes or str object representing the model identifier.
        """
        # 中文释义：返回该设备的型号/名称属性（bytes 或 str）。
        return self.vr.getStringTrackedDeviceProperty(  # 查询并返回型号
            self.index,  # 设备索引
            openvr.Prop_ModelNumber_String,  # 型号属性
        )

    def get_battery_percent(self):
        """Return the device battery percentage as a float in [0.0, 1.0].

        Returns:
            A float indicating battery percentage (OpenVR may use 0-1).
        """
        # 中文释义：返回设备电量百分比（float，[0,1]，OpenVR 可能使用 0-1 表示）。
        return self.vr.getFloatTrackedDeviceProperty(  # 查询并返回电量
            self.index,  # 设备索引
            openvr.Prop_DeviceBatteryPercentage_Float,  # 电量属性
        )

    def is_charging(self):
        """Return whether the device is currently charging (boolean).

        Returns:
            True if charging according to OpenVR, otherwise False.
        """
        # 中文释义：返回设备当前是否在充电（布尔）。
        return self.vr.getBoolTrackedDeviceProperty(  # 查询并返回充电状态
            self.index,  # 设备索引
            openvr.Prop_DeviceIsCharging_Bool,  # 充电状态属性
        )

    def sample(self, num_samples, sample_rate):
        """Take a timed sequence of pose samples from this tracked device.

        Args:
            num_samples: Number of samples to collect (int).
            sample_rate: Sampling rate in Hz (float).

        Returns:
            A pose_sample_buffer containing the collected samples and converted
            representations.
        """
        # 中文释义：从该设备采集定时序列的位姿样本；返回含样本与转换表示的 pose_sample_buffer。
        interval = 1 / sample_rate  # 采样间隔（秒）
        rtn = pose_sample_buffer()  # 创建样本缓冲区
        sample_start = time.time()  # 记录采样开始时间
        for i in range(num_samples):  # 采集指定数量样本
            start = time.time()  # 记录本次采样起始
            pose = get_pose(self.vr)  # 获取当前位姿快照
            rtn.append(  # 追加样本
                pose[self.index].mDeviceToAbsoluteTracking,  # 该设备的绝对跟踪矩阵
                time.time() - sample_start,  # 相对采样开始的时间戳
            )
            sleep_time = interval - (time.time() - start)  # 计算还需睡眠的时间
            if sleep_time > 0:  # 需要睡眠
                time.sleep(sleep_time)  # 睡眠补足采样间隔

        return rtn  # 返回缓冲区

    def get_pose_euler(self, pose=None):
        """Return the device pose as Euler angles and position (or None).

        If a pose object is provided it will be used, otherwise a fresh
        query is made. When the tracked pose is valid a list is returned in
        the format produced by convert_to_euler, otherwise None.

        Args:
            pose: Optional pose snapshot (as returned by get_pose).

        Returns:
            A list [x,y,z,yaw,pitch,roll] or None if the pose is invalid.
        """
        # 中文释义：以欧拉角+位置返回设备位姿（无效返回 None）。提供 pose 则复用，否则重新查询；
        # 位姿有效时返回 convert_to_euler 格式列表 [x,y,z,yaw,pitch,roll]。
        if pose == None:  # 未提供位姿快照
            pose = get_pose(self.vr)  # 重新查询
        if pose[self.index].bPoseIsValid:  # 位姿有效
            return convert_to_euler(pose[self.index].mDeviceToAbsoluteTracking)  # 转为欧拉角列表
        else:  # 位姿无效
            return None  # 返回 None

    def get_pose_matrix(self, pose=None):
        """Return the raw 3x4 device pose matrix when available, else None.

        Args:
            pose: Optional pose snapshot (as returned by get_pose).

        Returns:
            The 3x4 matrix (array-like) or None if the pose is invalid.
        """
        # 中文释义：返回原始 3x4 设备位姿矩阵，无效返回 None。
        if pose == None:  # 未提供位姿快照
            pose = get_pose(self.vr)  # 重新查询
        if pose[self.index].bPoseIsValid:  # 位姿有效
            return pose[self.index].mDeviceToAbsoluteTracking  # 返回 3x4 矩阵
        else:  # 位姿无效
            return None  # 返回 None

    def get_velocity(self, pose=None):
        """Return the linear velocity vector for the device if available.

        Args:
            pose: Optional pose snapshot (as returned by get_pose).

        Returns:
            The velocity vector or None if not available.
        """
        # 中文释义：返回设备线速度向量（不可用返回 None）。
        if pose == None:  # 未提供位姿快照
            pose = get_pose(self.vr)  # 重新查询
        if pose[self.index].bPoseIsValid:  # 位姿有效
            return pose[self.index].vVelocity  # 返回线速度
        else:  # 位姿无效
            return None  # 返回 None

    def get_angular_velocity(self, pose=None):
        """Return the angular velocity vector for the device if available.

        Args:
            pose: Optional pose snapshot (as returned by get_pose).

        Returns:
            The angular velocity vector or None if not available.
        """
        # 中文释义：返回设备角速度向量（不可用返回 None）。
        if pose == None:  # 未提供位姿快照
            pose = get_pose(self.vr)  # 重新查询
        if pose[self.index].bPoseIsValid:  # 位姿有效
            return pose[self.index].vAngularVelocity  # 返回角速度
        else:  # 位姿无效
            return None  # 返回 None

    def get_pose_quaternion(self, pose=None):
        """Return the device pose as a quaternion + position, or None.

        If the device pose is valid the quaternion is returned in the same
        layout produced by convert_to_quaternion, otherwise None.

        Args:
            pose: Optional pose snapshot (as returned by get_pose).

        Returns:
            A list [x,y,z,r_w,r_x,r_y,r_z] or None.
        """
        # 中文释义：以四元数+位置返回设备位姿（无效返回 None）。位姿有效时返回 convert_to_quaternion
        # 相同布局的 [x,y,z,r_w,r_x,r_y,r_z]。
        if pose == None:  # 未提供位姿快照
            pose = get_pose(self.vr)  # 重新查询
        if pose[self.index].bPoseIsValid:  # 位姿有效
            return convert_to_quaternion(pose[self.index].mDeviceToAbsoluteTracking)  # 转为四元数列表
        else:  # 位姿无效
            return None  # 返回 None

    def controller_state_to_dict(self, pControllerState):
        """Convert an OpenVR controller state struct into a friendly dict.

        The returned dictionary exposes useful fields (trigger value, trackpad
        axes, button pressed/touched masks and convenience booleans) suitable
        for higher-level handling of inputs.

        Note: Implementation borrowed from an external gist and follows the
        OpenVR controller state layout.

        Args:
            pControllerState: The raw controller state struct returned by
                OpenVR.

        Returns:
            A dict with human-friendly keys for common controller inputs.
        """
        # 中文释义：把 OpenVR 控制器状态结构体转为友好的字典，暴露扳机值、触控板轴、
        # 按钮按下/触摸掩码及便捷布尔等字段，便于上层处理输入。
        # This function is graciously borrowed from https://gist.github.com/awesomebytes/75daab3adb62b331f21ecf3a03b3ab46
        # docs: https://github.com/ValveSoftware/openvr/wiki/IVRSystem::GetControllerState
        # 中文释义：本函数取自外部 gist（链接见上），遵循 OpenVR 控制器状态布局。
        d = {}  # 初始化结果字典
        d["unPacketNum"] = pControllerState.unPacketNum  # 记录数据包序号
        # on trigger .y is always 0.0 says the docs：文档说明扳机 .y 恒为 0.0
        d["trigger"] = pControllerState.rAxis[1].x  # 扳机值取 rAxis[1].x
        # 0.0 on trigger is fully released：扳机 0.0 表示完全松开
        # -1.0 to 1.0 on joystick and trackpads：摇杆与触控板取值范围 -1.0 到 1.0
        d["trackpad_x"] = pControllerState.rAxis[0].x  # 触控板 X
        d["trackpad_y"] = pControllerState.rAxis[0].y  # 触控板 Y
        # These are published and always 0.0：以下各轴已发布但恒为 0.0
        # for i in range(2, 5):
        #     d['unknowns_' + str(i) + '_x'] = pControllerState.rAxis[i].x
        #     d['unknowns_' + str(i) + '_y'] = pControllerState.rAxis[i].y
        d["ulButtonPressed"] = pControllerState.ulButtonPressed  # 按钮按下位掩码
        d["ulButtonTouched"] = pControllerState.ulButtonTouched  # 按钮触摸位掩码
        # To make easier to understand what is going on：为便于理解，下面拆解出常用按钮
        # Second bit marks menu button：第 1 位（索引 1）标记菜单按钮
        d["menu_button"] = bool(pControllerState.ulButtonPressed >> 1 & 1)  # 菜单按钮
        # 32 bit marks trackpad：第 32 位标记触控板
        d["trackpad_pressed"] = bool(pControllerState.ulButtonPressed >> 32 & 1)  # 触控板按下
        d["trackpad_touched"] = bool(pControllerState.ulButtonTouched >> 32 & 1)  # 触控板触摸
        # third bit marks grip button：第 2 位（索引 2）标记握持按钮
        d["grip_button"] = bool(pControllerState.ulButtonPressed >> 2 & 1)  # 握持按钮
        # System button can't be read, if you press it
        # the controllers stop reporting
        # 中文释义：系统按钮无法读取，按下后控制器将停止上报。
        return d  # 返回结果字典

    def get_controller_inputs(self):
        """Poll the OpenVR controller state and return a parsed dict.

        Returns:
            A dict as produced by controller_state_to_dict describing the
            current controller inputs.
        """
        # 中文释义：轮询 OpenVR 控制器状态并返回解析后的字典。
        result, state = self.vr.getControllerState(self.index)  # 获取控制器状态
        return self.controller_state_to_dict(state)  # 解析并返回字典

    def trigger_haptic_pulse(self, duration_micros=1000, axis_id=0):
        """Cause a short haptic pulse on supported devices.

        Args:
            duration_micros: Pulse duration in microseconds (int).
            axis_id: Haptic axis/index for the device (int).
        """
        # 中文释义：在支持的设备上触发一次短触觉脉冲（duration_micros 微秒，axis_id 触觉轴）。
        self.vr.triggerHapticPulse(self.index, axis_id, duration_micros)  # 触发触觉脉冲


class vr_tracking_reference(vr_tracked_device):
    def get_mode(self):
        """Return the mode label of a tracking reference (decoded string).

        The returned string is decoded from bytes to UTF-8 and uppercased for
        convenience.
        """
        # 中文释义：返回跟踪参考（基站）的模式标签（解码后的字符串，转大写）。
        return (  # 返回解码并转大写的模式标签
            self.vr.getStringTrackedDeviceProperty(  # 查询模式标签属性
                self.index,  # 设备索引
                openvr.Prop_ModeLabel_String,  # 模式标签属性
            )
            .decode("utf-8")  # 解码为字符串
            .upper()  # 转大写
        )

    def sample(self, num_samples, sample_rate):
        """Notify that sampling a static tracking reference is unnecessary.

        Tracking references (base stations) typically do not move; this
        method prints a warning to indicate sampling is of limited use.
        """
        # 中文释义：提示对静态跟踪参考采样没有必要。基站通常不移动，此方法打印警告说明采样意义有限。
        print("Warning: Tracking References do not move, sample isn't much use...")  # 打印警告


class triad_openvr:
    def __init__(self, configfile_path=None):
        """Initialize an OpenVR helper instance and discover tracked devices.

        When a JSON configfile_path is provided it will be used to map known
        device serial numbers to friendly names and types. Otherwise devices
        are discovered automatically and assigned generated names.

        Args:
            configfile_path: Optional path to a JSON config describing known
                devices (defaults to None).
        """
        # 中文释义：初始化 OpenVR 辅助实例并发现被追踪设备。提供 JSON 配置文件路径时用于把已知设备序列号
        # 映射到友好名称与类型；否则自动发现设备并分配生成名称。
        ov = _require_openvr()  # 确保 openvr 可用
        # Initialize OpenVR in the：初始化 OpenVR
        self.vr = ov.init(ov.VRApplication_Other)  # 以其他应用类型初始化 OpenVR
        self.vrsystem = ov.VRSystem()  # 获取 VRSystem 接口

        # Initializing object to hold indexes for various tracked objects：初始化保存各类被追踪对象索引的容器
        self.object_names = {  # 按类别保存设备名列表
            "Tracking Reference": [],  # 跟踪参考（基站）
            "HMD": [],  # 头戴显示器
            "Controller": [],  # 控制器
            "Tracker": [],  # 追踪器
        }
        self.devices = {}  # 设备名到设备封装的映射
        self.device_index_map = {}  # 设备索引到设备名的映射
        poses = self.vr.getDeviceToAbsoluteTrackingPose(  # 获取绝对跟踪位姿列表
            ov.TrackingUniverseStanding,  # 站立式坐标系
            0,  # 起始索引
            ov.k_unMaxTrackedDeviceCount,  # 最大设备数
        )

        # Loading config file：加载配置文件
        if configfile_path:  # 提供了配置文件
            try:  # 尝试读取
                with open(configfile_path) as json_data:  # 打开 JSON 配置文件
                    config = json.load(json_data)  # 解析 JSON
            except (  # 读取失败
                OSError
            ):  # parent of IOError, OSError *and* WindowsError where available：IOError/OSError 等的父类
                print("config.json not found.")  # 打印未找到
                exit(1)  # 退出程序

            # Iterate through the pose list to find the active devices and determine their type
            # 中文释义：遍历位姿列表以找到活动设备并确定其类型
            for i in range(ov.k_unMaxTrackedDeviceCount):  # 遍历所有可能设备索引
                if poses[i].bDeviceIsConnected:  # 设备已连接
                    device_serial = self.vr.getStringTrackedDeviceProperty(  # 读取序列号
                        i,  # 设备索引
                        ov.Prop_SerialNumber_String,  # 序列号属性
                    ).decode("utf-8")  # 解码为字符串
                    for device in config["devices"]:  # 遍历配置中的设备
                        if device_serial == device["serial"]:  # 序列号匹配
                            device_name = device["name"]  # 取友好名称
                            self.object_names[device["type"]].append(device_name)  # 按类型登记名称
                            self.devices[device_name] = vr_tracked_device(  # 创建并保存设备封装
                                self.vr,  # OpenVR 实例
                                i,  # 设备索引
                                device["type"],  # 设备类型
                            )
        else:  # 未提供配置文件
            # Iterate through the pose list to find the active devices and determine their type
            # 中文释义：遍历位姿列表以找到活动设备并确定其类型
            for i in range(ov.k_unMaxTrackedDeviceCount):  # 遍历所有可能设备索引
                if poses[i].bDeviceIsConnected:  # 设备已连接
                    self.add_tracked_device(i)  # 自动添加该设备

    def __del__(self):
        """Shutdown the OpenVR runtime when the helper is being destroyed."""
        # 中文释义：析构时关闭 OpenVR 运行时。
        if openvr is None:  # openvr 未加载
            return  # 直接返回
        openvr.shutdown()  # 关闭 OpenVR

    def get_pose(self):
        """Return the latest OpenVR device-to-absolute tracking poses.

        This is a thin wrapper around the module-level get_pose helper that
        forwards this instance's OpenVR interface.
        """
        # 中文释义：返回最新的 OpenVR 设备到绝对坐标系的跟踪位姿（模块级 get_pose 的薄封装）。
        return get_pose(self.vr)  # 转发到模块级 get_pose

    def poll_vr_events(self):
        """Poll OpenVR events and update tracked device discovery.

        The method iterates over pending OpenVR events and handles device
        activation and deactivation events by adding or removing the
        corresponding tracked device wrappers.
        """
        # 中文释义：轮询 OpenVR 事件并更新设备发现，处理设备激活/停用事件（添加或移除对应封装）。
        event = openvr.VREvent_t()  # 创建事件结构体
        while self.vrsystem.pollNextEvent(event):  # 循环取出下一个事件
            if event.eventType == openvr.VREvent_TrackedDeviceActivated:  # 设备激活事件
                self.add_tracked_device(event.trackedDeviceIndex)  # 添加设备
            elif (  # 设备停用事件且该索引已被跟踪
                event.eventType == openvr.VREvent_TrackedDeviceDeactivated
                and event.trackedDeviceIndex in self.device_index_map
            ):
                # If we were already tracking this device, quit tracking it.
                # 中文释义：若此前已在跟踪该设备，则停止跟踪。
                self.remove_tracked_device(event.trackedDeviceIndex)  # 移除设备

    def add_tracked_device(self, tracked_device_index):
        """Add a tracked device by index and create a helper wrapper.

        The created wrapper is stored in self.devices and a generated friendly
        name is appended to self.object_names under the
        appropriate device class.

        Args:
            tracked_device_index: The OpenVR tracked device index (int).
        """
        # 中文释义：按索引添加被追踪设备并创建辅助封装，封装存入 self.devices，生成的友好名称追加到对应类别的 self.object_names。
        i = tracked_device_index  # 设备索引
        device_class = self.vr.getTrackedDeviceClass(i)  # 获取设备类别
        if device_class == openvr.TrackedDeviceClass_Controller:  # 控制器
            device_name = "controller_" + str(len(self.object_names["Controller"]) + 1)  # 生成控制器名
            self.object_names["Controller"].append(device_name)  # 登记名称
            self.devices[device_name] = vr_tracked_device(self.vr, i, "Controller")  # 保存封装
            self.device_index_map[i] = device_name  # 记录索引到名称映射
        elif device_class == openvr.TrackedDeviceClass_HMD:  # 头显
            device_name = "hmd_" + str(len(self.object_names["HMD"]) + 1)  # 生成头显名
            self.object_names["HMD"].append(device_name)  # 登记名称
            self.devices[device_name] = vr_tracked_device(self.vr, i, "HMD")  # 保存封装
            self.device_index_map[i] = device_name  # 记录索引到名称映射
        elif device_class == openvr.TrackedDeviceClass_GenericTracker:  # 通用追踪器
            device_name = "tracker_" + str(len(self.object_names["Tracker"]) + 1)  # 生成追踪器名
            self.object_names["Tracker"].append(device_name)  # 登记名称
            self.devices[device_name] = vr_tracked_device(self.vr, i, "Tracker")  # 保存封装
            self.device_index_map[i] = device_name  # 记录索引到名称映射
        elif device_class == openvr.TrackedDeviceClass_TrackingReference:  # 跟踪参考（基站）
            device_name = "tracking_reference_" + str(  # 生成基站名
                len(self.object_names["Tracking Reference"]) + 1,
            )
            self.object_names["Tracking Reference"].append(device_name)  # 登记名称
            self.devices[device_name] = vr_tracking_reference(  # 保存基站封装
                self.vr,  # OpenVR 实例
                i,  # 设备索引
                "Tracking Reference",  # 设备类型
            )
            self.device_index_map[i] = device_name  # 记录索引到名称映射

    def remove_tracked_device(self, tracked_device_index):
        """Remove a tracked device previously discovered by index.

        If the index is not known an Exception is raised.

        Args:
            tracked_device_index: The OpenVR tracked device index (int).
        """
        # 中文释义：按索引移除之前发现的设备；若索引未知则抛异常。
        if tracked_device_index in self.device_index_map:  # 索引已知
            device_name = self.device_index_map[tracked_device_index]  # 取设备名
            self.object_names[self.devices[device_name].device_class].remove(  # 从对应类别列表中移除名称
                device_name,
            )
            del self.device_index_map[tracked_device_index]  # 删除索引映射
            del self.devices[device_name]  # 删除设备封装
        else:  # 索引未知
            raise Exception(  # 抛出异常
                f"Tracked device index {tracked_device_index} not valid. Not removing.",
            )

    def rename_device(self, old_device_name, new_device_name):
        """Rename a discovered device in the internal registries.

        This updates both the self.devices mapping and the corresponding entry
        in self.object_names for the device's class.

        Args:
            old_device_name: Existing device key/name (str).
            new_device_name: New name to assign (str).
        """
        # 中文释义：在内部注册表中重命名设备，同时更新 self.devices 映射与对应类别 self.object_names 中的条目。
        self.devices[new_device_name] = self.devices.pop(old_device_name)  # 在新键下保存设备并移除旧键
        for i in range(  # 遍历该设备类别名称列表的索引
            len(self.object_names[self.devices[new_device_name].device_class]),
        ):
            if (  # 找到旧名称所在位置
                self.object_names[self.devices[new_device_name].device_class][i]
                == old_device_name
            ):
                self.object_names[self.devices[new_device_name].device_class][i] = (  # 替换为新名称
                    new_device_name
                )

    def print_discovered_objects(self):
        """Print a summary of discovered tracked devices and their properties.

        For tracking references additional mode/model information is printed.
        """
        # 中文释义：打印已发现设备及其属性的摘要；对跟踪参考额外打印模式/型号信息。
        for device_type in self.object_names:  # 遍历设备类别
            plural = device_type  # 类别单数形式
            if len(self.object_names[device_type]) != 1:  # 数量不为 1
                plural += "s"  # 拼成复数
            print("Found " + str(len(self.object_names[device_type])) + " " + plural)  # 打印发现数量
            for device in self.object_names[device_type]:  # 遍历该类别设备名
                if device_type == "Tracking Reference":  # 跟踪参考
                    print(  # 打印带模式/型号信息
                        "  "
                        + device
                        + " ("
                        + self.devices[device].get_serial()
                        + ", Mode "
                        + self.devices[device].get_model()
                        + ", "
                        + self.devices[device].get_model()
                        + ")",
                    )
                else:  # 其他类别
                    print(  # 打印序列号与型号
                        "  "
                        + device
                        + " ("
                        + self.devices[device].get_serial()
                        + ", "
                        + self.devices[device].get_model()
                        + ")",
                    )
