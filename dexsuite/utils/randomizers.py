# 模块：提供基于 torch 的随机位置与偏航采样器，支持向量化并行环境
"""Sample positions and yaw rotations with torch-native randomizers.

Samplers operate on the requested torch device and support batched returns for vectorized environments. Position units are caller-defined, while yaw angles are radians.
"""

from __future__ import annotations  # 启用延迟注解求值，注解可用前向引用

import math  # 数学常量与函数（如 inf）
from collections.abc import Callable, Sequence  # 类型标注：可调用对象与序列协议

import torch  # PyTorch 张量计算

from dexsuite.utils.aabb import AABB  # 轴对齐包围盒类型
from dexsuite.utils.globals import get_device, get_n_envs  # 全局设备与并行环境数量

# Orientation (kept here for future composable pose samplers)
from dexsuite.utils.orientation_utils import (  # 导入姿态/四元数工具
    quat_mul_wxyz_torch,  # WXYZ 顺序四元数乘法
    rpy_to_quat_wxyz_torch,  # 欧拉角 roll-pitch-yaw 转 WXYZ 四元数
    yaw_quat_wxyz_torch,  # 偏航角转纯偏航 WXYZ 四元数
)  # 姿态工具导入结束

TensorLike = Sequence[float] | torch.Tensor  # 接受浮点序列或 torch 张量的类型别名


# --------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------- #


def _resolve_batch_size_and_return_1d(  # 根据 env_idx 推断批大小与返回维度
    env_idx: Sequence[int] | torch.Tensor | None,  # 可选：被重置的环境索引
) -> tuple[int, bool]:  # 返回 (批大小, 是否压成 1D)
    """Infer batch size and whether to return a 1D vector.

    Rules:
        - If env_idx is provided, B = len(env_idx) and return_1d is False.
        - Otherwise, B = get_n_envs() and return_1d is True when B == 1.

    Args:
        env_idx: Optional sequence/tensor of indices being reset.

    Returns:
        Tuple[int, bool]: (B, return_1d).
    """
    if env_idx is not None:  # 若显式给出环境子集
        if isinstance(env_idx, torch.Tensor):  # 张量形式索引
            batch_size = int(env_idx.numel())  # 批大小为元素个数
        else:  # 序列形式索引
            batch_size = len(env_idx)  # 批大小为序列长度
        return batch_size, False  # 有子集时始终返回二维
    batch_size = int(get_n_envs())  # 未给子集则取全局并行环境数
    return batch_size, (batch_size == 1)  # 单环境时返回 1D


def _maybe_1d(x: torch.Tensor, return_1d: bool) -> torch.Tensor:  # 按需把 (1,3) 压成 (3,)
    """Return (3,) if return_1d and x is (1, 3); otherwise return x unchanged."""
    if return_1d and x.ndim == 2 and x.shape[0] == 1:  # 仅单环境且形状为 (1,3) 时
        return x.squeeze(0)  # 去掉首维得到 (3,)
    return x  # 其他情况原样返回


def _as_tensor3(x: TensorLike, device: torch.device) -> torch.Tensor:  # 把输入转成设备上 (3,) float32
    """Convert input to a (3,) float32 tensor on device."""
    t = torch.as_tensor(x, dtype=torch.float32, device=device)  # 转换数据类型和所在设备
    if t.numel() != 3:  # 校验元素个数必须为 3
        raise ValueError(f"Expected 3 numbers for a point, got shape {tuple(t.shape)}")  # 形状不合法时报错
    return t.reshape(3)  # 统一为一维长度 3


def _parse_band(band: float | Sequence[float]) -> tuple[float, float]:  # 把带宽参数规范为 (bx, by)
    """Normalize band argument to (bx, by)."""
    if isinstance(band, (int, float)):  # 标量时两轴使用同一半宽
        return float(band), float(band)  # 返回 (band, band)
    bx, by, *_ = list(band) + [band[-1]] * (2 - len(band))  # 序列不足两项时用末元素补齐
    return float(bx), float(by)  # 返回两轴半宽


def _parse_band3(  # 把标量或序列规范为 (bx, by, bz)
    band: float | Sequence[float],  # 输入带宽：标量或序列
) -> tuple[float, float, float]:  # 返回三轴半宽
    """Normalize a scalar or sequence to `(bx, by, bz)`."""
    if isinstance(band, (int, float)):  # 标量：三轴同值
        value = float(band)  # 统一转浮点
        return value, value, value  # 返回三个相同值
    vals = list(band)  # 序列转列表
    if len(vals) == 1:  # 只有一个值时三轴同值
        value = float(vals[0])  # 取唯一值
        return value, value, value  # 三轴相同
    if len(vals) == 2:  # 两个值时 z 取 x、y 的较大者
        bx, by = float(vals[0]), float(vals[1])  # 前两项作为 x、y
        return bx, by, max(bx, by)  # z 用较大半宽
    return float(vals[0]), float(vals[1]), float(vals[2])  # 三个及以上取前三项


def _margin_tensor(  # 把 margin 转成 (3,) 浮点张量
    margin: float | Sequence[float],  # 标量或三轴收缩量
    device: torch.device,  # 目标设备
) -> torch.Tensor:  # 返回 (3,) 张量
    """Return margin as a float32 `(3,)` tensor."""
    if isinstance(margin, (int, float)):  # 标量：三轴相同
        return torch.full((3,), float(margin), dtype=torch.float32, device=device)  # 构造三元素张量
    return torch.as_tensor(margin, dtype=torch.float32, device=device).reshape(3)  # 序列转 (3,) 张量


def _shrink_aabb_for_margin(  # 对 AABB 施加边距后返回有序的 lo/hi/center
    box: AABB,  # 输入包围盒
    margin: float | Sequence[float],  # 收缩边距
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # (下界, 上界, 中心)
    """Return ordered `(lo, hi, center)` tensors after applying margin."""
    margin_tensor = _margin_tensor(margin, box.device)  # 边距转张量
    lo = box.min + margin_tensor  # 下界向内收缩
    hi = box.max - margin_tensor  # 上界向内收缩
    center = box.center()  # 计算原盒中心
    lo = torch.minimum(lo, center)  # 防止下界越过中心
    hi = torch.maximum(hi, center)  # 防止上界越过中心
    return lo, hi, center  # 返回收缩后的边界与中心


def _sample_xyz_with_explicit_ranges(  # 存在显式轴范围时按范围采样 XYZ
    *,  # 以下均为关键字参数
    batch_size: int,  # 采样批大小
    center: torch.Tensor,  # 采样中心 (3,)
    lo: torch.Tensor,  # 有效区域下界 (3,)
    hi: torch.Tensor,  # 有效区域上界 (3,)
    band_xyz: float | Sequence[float],  # 中心带宽
    range_x: tuple[float, float] | None,  # x 轴显式范围
    range_y: tuple[float, float] | None,  # y 轴显式范围
    range_z: tuple[float, float] | None,  # z 轴显式范围
    clamp: bool,  # 是否最终夹紧到 lo/hi
) -> torch.Tensor:  # 返回 (B,3) 位置
    """Sample XYZ uniformly when one or more explicit axis ranges are provided."""
    dev = lo.device  # 取张量所在设备
    use_range = [range_x is not None, range_y is not None, range_z is not None]  # 各轴是否使用显式范围
    ranges = [range_x, range_y, range_z]  # 各轴范围列表
    final_lo = lo.clone()  # 各轴最终下界副本
    final_hi = hi.clone()  # 各轴最终上界副本

    bx, by, bz = _parse_band3(band_xyz)  # 解析中心带宽
    half_ext = torch.minimum(center - lo, hi - center)  # 中心到两侧边界的最小半宽
    radii = torch.minimum(  # 带宽受限后的实际半径
        torch.tensor([bx, by, bz], device=dev),  # 三轴带宽张量
        half_ext,  # 与半宽取较小值
    ).clamp_min(0.0)  # 半径不为负

    for axis, has_range in enumerate(use_range):  # 逐轴决定采样边界
        if has_range:  # 该轴使用显式范围
            axis_lo, axis_hi = float(ranges[axis][0]), float(ranges[axis][1])  # 取出范围上下限
            clipped_lo = max(axis_lo, float(lo[axis]))  # 与有效下界取交集
            clipped_hi = min(axis_hi, float(hi[axis]))  # 与有效上界取交集
            if clipped_lo > clipped_hi:  # 范围与有效区间无交集时
                clipped_lo = clipped_hi = float(center[axis])  # 退化为中心点
            final_lo[axis] = clipped_lo  # 记录该轴下界
            final_hi[axis] = clipped_hi  # 记录该轴上界
            continue  # 该轴处理完毕

        final_lo[axis] = float(center[axis] - radii[axis])  # 无范围时用中心减半径
        final_hi[axis] = float(center[axis] + radii[axis])  # 无范围时用中心加半径

    u = torch.rand(batch_size, 3, device=dev)  # 三轴均匀随机数
    pos = final_lo + u * (final_hi - final_lo)  # 线性映射到各轴区间
    if clamp:  # 需要夹紧时
        pos = torch.minimum(torch.maximum(pos, lo), hi)  # 夹回有效区域内
    return pos  # 返回采样结果


def _sample_xyz_from_band(  # 从中心对齐的长方体或椭球带内采样
    *,  # 关键字参数
    batch_size: int,  # 批大小
    center: torch.Tensor,  # 中心 (3,)
    lo: torch.Tensor,  # 下界 (3,)
    hi: torch.Tensor,  # 上界 (3,)
    band_xyz: float | Sequence[float],  # 三轴带宽
    mode: str,  # "box" 或 "ellipsoid"
    clamp: bool,  # 是否夹紧
) -> torch.Tensor:  # 返回 (B,3)
    """Sample XYZ from a center-aligned box or ellipsoid band."""
    dev = lo.device  # 设备
    bx, by, bz = _parse_band3(band_xyz)  # 解析带宽
    half_ext = torch.minimum(center - lo, hi - center)  # 中心到边界的最小半宽
    radii = torch.minimum(  # 实际采样半径
        torch.tensor([bx, by, bz], device=dev),  # 带宽张量
        half_ext,  # 不得超过半宽
    ).clamp_min(0.0)  # 非负

    sample_mode = mode.lower()  # 统一小写便于比较
    if sample_mode == "box":  # 长方体均匀采样
        offsets = (torch.rand(batch_size, 3, device=dev) * 2.0 - 1.0) * radii.reshape(1, 3)  # 各轴 [-1,1] 乘半径
        pos = center.reshape(1, 3) + offsets  # 平移到中心
    elif sample_mode == "ellipsoid":  # 椭球体内均匀采样
        noise = torch.randn(batch_size, 3, device=dev)  # 标准正态噪声
        unit = noise / torch.linalg.norm(noise, dim=1, keepdim=True).clamp_min(1e-9)  # 归一化为单位方向
        scale = torch.rand(batch_size, 1, device=dev).pow(1.0 / 3.0)  # 体积均匀的径向缩放
        pos = center.reshape(1, 3) + scale * unit * radii.reshape(1, 3)  # 按方向与半径缩放
    else:  # 非法模式
        raise ValueError("mode must be 'box' or 'ellipsoid'")  # 抛出错误

    if clamp:  # 需要夹紧时
        pos = torch.minimum(torch.maximum(pos, lo), hi)  # 夹回有效区域
    return pos  # 返回位置


def _xy_collision_mask(  # 计算违反两两 XY 间距约束的样本行掩码
    poses: list[torch.Tensor],  # K 个 (B,3) 位置列表
    *,  # 关键字参数
    min_sep: float,  # 最小间距
    max_sep: float,  # 最大间距
    device: torch.device,  # 设备
) -> torch.Tensor:  # 返回 (B,) 布尔掩码
    """Return a boolean mask for rows violating the pairwise XY separation constraints."""
    k = len(poses)  # 位置个数
    xy = torch.stack([pos[:, :2] for pos in poses], dim=1)  # 堆叠为 (B,K,2) 的 XY
    distances = torch.linalg.norm(xy.unsqueeze(2) - xy.unsqueeze(1), dim=-1)  # 两两欧氏距离 (B,K,K)
    diagonal = torch.eye(k, device=device, dtype=torch.bool).unsqueeze(0)  # 对角线掩码，排除自身

    distances_no_diag_for_min = torch.where(  # 求最小间距时忽略对角线
        diagonal,  # 对角线位置
        torch.full_like(distances, torch.inf),  # 置为无穷大
        distances,  # 其余保持原距离
    )  # torch.where 结束
    too_close = (distances_no_diag_for_min < min_sep).any(dim=(1, 2))  # 任一间距过近的行

    if math.isinf(float(max_sep)):  # 若最大间距无上限
        too_far = torch.zeros_like(too_close)  # 不存在过远
    else:  # 有最大间距约束
        distances_no_diag_for_max = torch.where(diagonal, torch.zeros_like(distances), distances)  # 对角线置零
        too_far = (distances_no_diag_for_max > max_sep).any(dim=(1, 2))  # 任一间距过远的行

    return too_close | too_far  # 过近或过远均标记为坏样本


# --------------------------------------------------------------------- #
# Position randomizers (plane and box)
# --------------------------------------------------------------------- #


class TwoDPosRandomizer:  # 二维平面位置随机器（XY 可变，z 固定）
    """Sample uniform XY positions with optional center bands.

    This sampler produces planar positions and attaches a fixed z coordinate.

    Args:
        x_range: Inclusive (x_low, x_high) in meters for box-mode sampling.
        y_range: Inclusive (y_low, y_high) in meters for box-mode sampling.
        z: Fixed z height in meters if not overridden at call time.

    Example:
        >>> r2d = TwoDPosRandomizer((0.1, 0.65), (-0.4, 0.4), z=0.2)
        >>> r2d.sample(env_idx=None).shape     # if get_n_envs()==1
        torch.Size([3])
        >>> r2d.sample(env_idx=[0,1,2]).shape  # subset of a vectorized scene
        torch.Size([3, 3])
    """

    def __init__(  # 构造函数
        self,  # 实例
        x_range: tuple[float, float],  # x 轴采样范围（米）
        y_range: tuple[float, float],  # y 轴采样范围（米）
        *,  # 后续为关键字参数
        z: float = 0.0,  # 固定 z 高度（米）
    ) -> None:  # 无返回值
        """Initialize the object.

        Args:
        x_range: Inclusive sampling range for X values.
        y_range: Inclusive sampling range for Y values.
        z: Fixed Z value for sampled positions.
        """
        self._x_lo, self._x_hi = map(float, x_range)  # 保存 x 下界与上界
        self._y_lo, self._y_hi = map(float, y_range)  # 保存 y 下界与上界
        self._z = float(z)  # 保存固定 z
        self._device = get_device()  # 记录运行设备

    def sample(  # 在平面上采样位置
        self,  # 实例
        *,  # 关键字参数
        env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集，控制批大小与返回维度
        around_xy: TensorLike | None = None,  # 可选 XY 中心
        band_xy: float | Sequence[float] | None = None,  # 可选 XY 半宽
        mode: str = "square",  # "square" 或 "circle"
        clamp_to: AABB | None = None,  # 可选夹紧包围盒
        z: float | None = None,  # 可选 z 覆盖值
    ) -> torch.Tensor:  # 返回 (3,) 或 (B,3)
        """Sample positions on the plane.

        If around_xy and band_xy are provided, sample inside the band around
        the center. Otherwise sample uniformly inside the configured x/y ranges.

        Args:
            env_idx: Optional subset of env indices; controls batch size and 1D/2D return.
            around_xy: Optional (2,) center [x, y] to sample offsets around.
            band_xy: Half-width(s) in meters; scalar or (bx, by).
            mode: Value "square" or "circle" (area-uniform disk/ellipse when "circle").
            clamp_to: Optional AABB to clamp outputs into.
            z: Optional z override (meters).

        Returns:
            torch.Tensor: (3,) if single-env/no subset; otherwise (B, 3).
        """
        batch_size, return_1d = _resolve_batch_size_and_return_1d(env_idx)  # 解析批大小与返回维度
        dev = self._device  # 设备
        z_val = float(self._z if z is None else z)  # 确定 z 值

        if around_xy is not None and band_xy is not None:  # 提供中心与带宽时按带采样
            cx, cy, _ = _as_tensor3([*around_xy, 0.0], dev)  # 取出中心 x、y
            bx, by = _parse_band(band_xy)  # 解析两轴半宽

            if mode == "square":  # 方形均匀采样
                offs = (torch.rand(batch_size, 2, device=dev) * 2.0 - 1.0) * torch.tensor(  # 各轴 [-1,1] 乘半宽
                    [bx, by],  # 两轴半宽
                    device=dev,  # 目标设备
                )  # 偏移量构造完成
                xy = torch.stack([cx, cy]).unsqueeze(0) + offs  # 中心 + 偏移
            elif mode == "circle":  # 圆/椭圆内面积均匀采样
                theta = 2 * torch.pi * torch.rand(batch_size, device=dev)  # 均匀角度
                r = torch.rand(batch_size, device=dev).sqrt()  # area-uniform，按面积均匀采样
                rx = bx * r  # 半径按 sqrt 缩放
                xy = torch.stack(  # 组合 x、y 坐标
                    [  # 坐标列表
                        cx + rx * torch.cos(theta),  # x 分量
                        cy + (by / max(bx, 1e-8)) * rx * torch.sin(theta),  # y 分量按长短轴比缩放
                    ],  # 坐标列表结束
                    dim=1,  # 沿最后一维堆叠
                )  # xy 构造完成
            else:  # 非法模式
                raise ValueError("mode must be 'square' or 'circle'")  # 抛出错误
        else:  # 未提供带参数时在全范围均匀采样
            x = self._x_lo + torch.rand(batch_size, device=dev) * (self._x_hi - self._x_lo)  # x 均匀采样
            y = self._y_lo + torch.rand(batch_size, device=dev) * (self._y_hi - self._y_lo)  # y 均匀采样
            xy = torch.stack([x, y], dim=1)  # 组合为 (B,2)

        pos = torch.cat([xy, torch.full((batch_size, 1), z_val, device=dev)], dim=1)  # 拼接固定 z
        if clamp_to is not None:  # 需要夹紧时
            pos = clamp_to.clamp(pos)  # 夹入包围盒
        return _maybe_1d(pos, return_1d)  # 按需压成一维

    __call__ = sample  # 实例可直接调用采样方法


class ThreeDPosRandomizer:  # 三维长方体位置随机器
    """Sample uniform XYZ positions inside a rectangular box.

    Args:
        x_range: Inclusive (x_low, x_high) in meters.
        y_range: Inclusive (y_low, y_high) in meters.
        z_range: Inclusive (z_low, z_high) in meters.

    Example:
        >>> r3d = ThreeDPosRandomizer(x_range=(0.1, 0.65), y_range=(-0.4, 0.4), z_range=(0.0, 0.4))
        >>> r3d.sample(env_idx=None).shape      # if get_n_envs()==1
        torch.Size([3])
        >>> r3d.sample(env_idx=[2, 4, 7]).shape # subset of a vectorized scene
        torch.Size([3, 3])
    """

    def __init__(  # 构造函数
        self,  # 实例
        *,  # 关键字参数
        x_range: tuple[float, float],  # x 轴采样范围（米）
        y_range: tuple[float, float],  # y 轴采样范围（米）
        z_range: tuple[float, float],  # z 轴采样范围（米）
    ):  # 无返回注解
        """Initialize the object.

        Args:
        x_range: Inclusive sampling range for X values.
        y_range: Inclusive sampling range for Y values.
        z_range: Inclusive sampling range for Z values.
        """
        self._x_lo, self._x_hi = map(float, x_range)  # 保存 x 上下界
        self._y_lo, self._y_hi = map(float, y_range)  # 保存 y 上下界
        self._z_lo, self._z_hi = map(float, z_range)  # 保存 z 上下界
        self._device = get_device()  # 记录运行设备

    def sample(  # 在配置的长方体内均匀采样
        self,  # 实例
        *,  # 关键字参数
        env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
        freeze_axes: Sequence[str] | None = None,  # 需冻结的轴名
        freeze_values: TensorLike | None = None,  # 冻结轴取值
    ) -> torch.Tensor:  # 返回 (3,) 或 (B,3)
        """Sample uniformly inside the configured ranges.

        Args:
            env_idx: Optional subset of env indices; controls batch size and 1D/2D return.
            freeze_axes: Optional iterable of axes to hold constant, e.g., ("z",).
            freeze_values: Value (3,) values used when freezing axes; defaults to zeros.

        Returns:
            torch.Tensor: (3,) if single-env/no subset; otherwise (B, 3).
        """
        batch_size, return_1d = _resolve_batch_size_and_return_1d(env_idx)  # 解析批大小与返回维度
        dev = self._device  # 设备
        x = self._x_lo + torch.rand(batch_size, device=dev) * (self._x_hi - self._x_lo)  # x 均匀采样
        y = self._y_lo + torch.rand(batch_size, device=dev) * (self._y_hi - self._y_lo)  # y 均匀采样
        z = self._z_lo + torch.rand(batch_size, device=dev) * (self._z_hi - self._z_lo)  # z 均匀采样
        pos = torch.stack([x, y, z], dim=1)  # 组合为 (B,3)

        if freeze_axes:  # 存在需冻结的轴时
            axes = {"x": 0, "y": 1, "z": 2}  # 轴名到列索引映射
            fv = _as_tensor3(  # 冻结值转 (3,) 张量
                freeze_values if freeze_values is not None else [0, 0, 0],  # 缺省为全零
                dev,  # 设备
            )  # 转换完成
            for a in freeze_axes:  # 逐个冻结轴
                pos[:, axes[a]] = fv[axes[a]]  # 覆盖该列取值

        return _maybe_1d(pos, return_1d)  # 按需压成一维

    __call__ = sample  # 实例可直接调用采样方法


# --------------------------------------------------------------------- #
# Rotation sampler (yaw delta)
# --------------------------------------------------------------------- #


class YawRandomizer:  # 偏航角随机器
    """Sample yaw deltas using a device-aware torch RNG."""

    def __init__(self, yaw_range: tuple[float, float] = (-torch.pi, torch.pi)) -> None:  # 构造函数，默认全周偏航
        """Initialize the object.

        Args:
        yaw_range: Inclusive sampling range for yaw angles in radians.
        """
        self._yaw_lo, self._yaw_hi = yaw_range  # 保存偏航范围
        self._device = get_device()  # 记录运行设备
        self._yaw_width = self._yaw_hi - self._yaw_lo  # 计算范围宽度

    def sample_yaw(  # 在偏航范围内均匀采样
        self,  # 实例
        *,  # 关键字参数
        env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
    ) -> torch.Tensor:  # 返回标量或 (B,)
        """Sample yaw angle(s) uniformly in yaw_range.

        Args:
            env_idx: Environment indices to reset or sample. Defaults to None.

        Returns:
                    torch.Tensor: Scalar if get_n_envs() == 1 and env_idx is None;
                    otherwise a (B,) tensor.
        """
        batch_size, return_1d = _resolve_batch_size_and_return_1d(env_idx)  # 解析批大小与返回维度
        y = self._yaw_lo + torch.rand(batch_size, device=self._device) * self._yaw_width  # 均匀采样偏航
        return y.squeeze(0) if return_1d else y  # 单环境压成标量

    def __call__(self) -> torch.Tensor:  # 返回仅偏航随机的 rpy 向量
        """Return a roll-pitch-yaw vector with only yaw randomized."""
        y = self.sample_yaw()  # 采样偏航角
        z = torch.zeros((), dtype=torch.float32, device=self._device)  # 零值标量
        return torch.stack([z, z, y], dim=-1)  # (3,)，堆叠为三维方向向量

    def delta_quat(  # 返回纯偏航四元数增量（WXYZ）
        self,  # 实例
        yaw: float | torch.Tensor | None = None,  # 偏航角，缺省时随机采样
        *,  # 关键字参数
        env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
    ) -> torch.Tensor:  # 返回 (4,) 或 (B,4)
        """Return a pure-yaw quaternion delta in WXYZ convention.

                Shape rules match other randomizers:
                    - single env + no env_idx -> (4,)
                    - otherwise               -> (B, 4)

        Args:
            yaw: Yaw angle in radians. Defaults to None.
            env_idx: Environment indices to reset or sample. Defaults to None.
        """
        batch_size, return_1d = _resolve_batch_size_and_return_1d(env_idx)  # 解析批大小与返回维度
        if yaw is None:  # 未提供偏航角时
            yaw_t = self.sample_yaw(env_idx=env_idx)  # 随机采样
        else:  # 提供偏航角时
            yaw_t = torch.as_tensor(yaw, dtype=torch.float32, device=self._device)  # 转张量
            if yaw_t.ndim == 0:  # 标量
                yaw_t = yaw_t.expand(batch_size)  # 扩展为批大小
            else:  # 非标量
                yaw_t = yaw_t.reshape(-1)  # 拉平为一维
                if yaw_t.numel() == 1 and batch_size > 1:  # 单个值需广播
                    yaw_t = yaw_t.expand(batch_size)  # 扩展到批大小
                elif yaw_t.numel() != batch_size:  # 元素数不匹配
                    raise ValueError(  # 抛出错误
                        "yaw must have "  # 错误信息前半
                        f"{batch_size} elements for env_idx batch, got {yaw_t.numel()}",  # 期望与实际元素数
                    )  # 错误构造结束

        dq = yaw_quat_wxyz_torch(yaw_t.reshape(-1))  # 偏航转四元数
        return dq.squeeze(0) if return_1d else dq  # 单环境压成一维

    def quat(  # 在可选基础姿态上叠加随机或给定偏航
        self,  # 实例
        *,  # 关键字参数
        base_euler: TensorLike | None = None,  # 基础 roll-pitch-yaw
        base_quat: TensorLike | None = None,  # 基础 WXYZ 四元数
        yaw: float | torch.Tensor | None = None,  # 偏航覆盖值
        frame: str = "world",  # 叠加坐标系
        env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
    ) -> torch.Tensor:  # 返回 (4,) 或 (B,4)
        """Apply a random (or provided) yaw on top of an optional base rotation.

        Args:
            base_euler: Optional base roll/pitch/yaw (radians), shape (3,) or (B,3).
            base_quat: Optional base quaternion in WXYZ, shape (4,) or (B,4).
            yaw: Optional yaw override (radians), scalar or (B,).
            frame: Value "world" (post-multiply) or "local" (pre-multiply).
            env_idx: Optional subset of env indices; controls batch size and 1D/2D return.

        Returns:
            torch.Tensor: (4,) if single-env/no subset; otherwise (B, 4).
        """
        if (base_euler is not None) and (base_quat is not None):  # 两种基础姿态不能同时提供
            raise ValueError("Provide at most one of base_euler or base_quat.")  # 抛出错误

        batch_size, return_1d = _resolve_batch_size_and_return_1d(env_idx)  # 解析批大小与返回维度

        if base_euler is None and base_quat is None:  # 无基础姿态时用单位四元数
            base_quat_t = torch.tensor(  # 构造单位四元数
                [1.0, 0.0, 0.0, 0.0],  # WXYZ：无旋转
                dtype=torch.float32,  # 单精度
                device=self._device,  # 设备
            )  # 构造完成
        elif base_euler is not None:  # 提供欧拉角时
            e = torch.as_tensor(  # 欧拉角转张量
                list(base_euler),  # 序列化输入
                dtype=torch.float32,  # 单精度
                device=self._device,  # 设备
            )  # 转换完成
            base_quat_t = rpy_to_quat_wxyz_torch(e)  # 欧拉角转四元数
        else:  # 提供四元数时
            base_quat_t = torch.as_tensor(  # 四元数转张量
                list(base_quat),  # 序列化输入
                dtype=torch.float32,  # 单精度
                device=self._device,  # 设备
            )  # 转换完成

        # Ensure shapes are (B,4) for consistent broadcasting and return semantics.
        base_quat_t = base_quat_t.to(dtype=torch.float32, device=self._device)  # 统一精度与设备
        if base_quat_t.ndim == 1:  # (4,) 时广播
            base_quat_t = base_quat_t.unsqueeze(0).expand(batch_size, 4)  # 扩展到 (B,4)
        elif base_quat_t.ndim == 2:  # 已是二维
            if base_quat_t.shape[0] == 1 and batch_size > 1:  # 单行需广播
                base_quat_t = base_quat_t.expand(batch_size, 4)  # 扩展到批大小
            elif base_quat_t.shape[0] != batch_size:  # 行数不匹配
                raise ValueError(  # 抛出错误
                    "base quaternion batch mismatch: expected "  # 错误信息前半
                    f"{batch_size} rows, got {base_quat_t.shape[0]}",  # 期望与实际行数
                )  # 错误构造结束
        else:  # 非法维数
            raise ValueError(  # 抛出错误
                f"base quaternion must have shape (4,) or (B,4), got {tuple(base_quat_t.shape)}",  # 形状提示
            )  # 错误构造结束

        dq = self.delta_quat(yaw, env_idx=env_idx).reshape(batch_size, 4)  # 计算偏航增量四元数
        frame = frame.lower()  # 统一小写
        if frame == "world":  # 世界系：后乘
            out = quat_mul_wxyz_torch(base_quat_t, dq)  # base * delta，基准四元数左乘增量
        elif frame == "local":  # 局部系：前乘
            out = quat_mul_wxyz_torch(dq, base_quat_t)  # delta * base，增量左乘基准四元数
        else:  # 非法坐标系
            raise ValueError("frame must be 'world' or 'local'.")  # 抛出错误

        return out.squeeze(0) if return_1d else out  # 单环境压成一维


# --------------------------------------------------------------------- #
# AABB-based samplers (now delegating to pose randomizers)
# --------------------------------------------------------------------- #


def sample_in_aabb_uniform(  # 在 AABB 内均匀采样
    box: AABB,  # 采样包围盒
    *,  # 关键字参数
    env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
    margin: float | Sequence[float] = 0.0,  # 边界收缩量
) -> torch.Tensor:  # 返回 (3,) 或 (B,3)
    """Sample uniformly inside an AABB (delegates to ThreeDPosRandomizer).

    This is the recommended API for task resets in Dexsuite.

    Args:
        box: AABB defining the sampling region (world frame).
        env_idx: Optional subset of env indices to sample for. If provided, the function returns a (B, 3) tensor even when B == 1.
        margin: Scalar or (mx, my, mz) shrink applied to both sides of the box before sampling. Positive margin shrinks; negative expands.

    Returns:
        torch.Tensor: (3,) if single-env/no subset; otherwise (B, 3).

    Example:
        >>> box = AABB.from_lists([0.1,-0.4,-0.1], [0.65,0.4,0.4])
        >>> p = sample_in_aabb_uniform(box, env_idx=None)           # (3,) if n_envs==1
        >>> P = sample_in_aabb_uniform(box, env_idx=[0,1,7,9])      # (4,3)
    """
    lo, hi, _ = _shrink_aabb_for_margin(box, margin)  # 计算收缩后的边界

    r3d = ThreeDPosRandomizer(  # 构造三维位置随机器
        x_range=(float(lo[0]), float(hi[0])),  # x 轴范围
        y_range=(float(lo[1]), float(hi[1])),  # y 轴范围
        z_range=(float(lo[2]), float(hi[2])),  # z 轴范围
    )  # 构造完成
    return r3d.sample(env_idx=env_idx)  # 采样返回


def sample_in_aabb_center(  # 返回 AABB 中心点
    box: AABB,  # 包围盒
    *,  # 关键字参数
    env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
) -> torch.Tensor:  # 返回 (3,) 或 (B,3)
    """Return the center point(s) of an AABB.

    Args:
        box: AABB defining the region.
        env_idx: Optional subset of env indices to produce (B, 3) output.

    Returns:
        torch.Tensor: (3,) if single-env/no subset; otherwise (B, 3).
    """
    batch_size, return_1d = _resolve_batch_size_and_return_1d(env_idx)  # 解析批大小与返回维度
    c = box.center().reshape(1, 3).expand(batch_size, 3)  # 中心广播到批大小
    return _maybe_1d(c, return_1d)  # 按需压成一维


def sample_in_aabb_center_xyz_band(  # 在 AABB 中心附近按 XYZ 带或显式范围采样
    box: AABB,  # 采样包围盒
    *,  # 关键字参数
    band_xyz: float | Sequence[float] = 0.0,  # 三轴带宽
    mode: str = "box",  # "box" (cuboid) or "ellipsoid" (uniform volume)（长方体或椭球体，体积均匀采样）
    range_x: tuple[float, float] | None = None,  # x 轴显式范围
    range_y: tuple[float, float] | None = None,  # y 轴显式范围
    range_z: tuple[float, float] | None = None,  # z 轴显式范围
    env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
    margin: float | Sequence[float] = 0.0,  # 边界收缩量
    clamp: bool = True,  # 是否最终夹紧
) -> torch.Tensor:  # 返回 (3,) 或 (B,3)
    """Sample around an AABB center in XYZ, with optional per-axis ranges.

    Sampling can be specified in two ways:

    1. Bands around the center (default):
       - band_xyz provides scalar or (bx, by, bz) half-widths in meters.
       - mode="box" samples uniformly in a center-aligned cuboid.
       - mode="ellipsoid" samples uniformly by volume in a center-aligned ellipsoid.
       - Bands are limited by the AABB half-extents (after applying margin).

    2. Explicit per-axis ranges:
       - range_x, range_y, range_z are absolute world-coordinate ranges.
       - Each provided axis is sampled uniformly from the intersection between the
         given range and the margin-adjusted AABB.
       - Any axis with an explicit range uses that range instead of band_xyz and mode.

    Batch semantics:
    - If get_n_envs() == 1 and env_idx is None, returns a tensor with shape (3,).
    - Otherwise returns a tensor with shape (B, 3), where B is len(env_idx) or n_envs.

    Args:
        box: AABB defining the region (world frame).
        band_xyz: Scalar or (bx, by, bz) half-widths in meters around the AABB center.
        mode: Value "box" (cuboid) or "ellipsoid" (uniform volume). Ignored on axes with explicit ranges.
        range_x: Optional (low, high) world range for the x-axis.
        range_y: Optional (low, high) world range for the y-axis.
        range_z: Optional (low, high) world range for the z-axis.
        env_idx: Optional subset of environment indices; controls batch size and 1D or 2D return shape.
        margin: Scalar or (mx, my, mz) shrink applied to the AABB before sampling.
        clamp: If True, clamp final samples back into the margin-adjusted AABB.

    Returns:
        torch.Tensor: Sampled position(s) with shape (3,) or (B, 3).
    """
    batch_size, return_1d = _resolve_batch_size_and_return_1d(env_idx)  # 解析批大小与返回维度
    lo, hi, center = _shrink_aabb_for_margin(box, margin)  # 计算收缩边界与中心

    if any(axis_range is not None for axis_range in (range_x, range_y, range_z)):  # 存在显式轴范围时
        pos = _sample_xyz_with_explicit_ranges(  # 按显式范围采样
            batch_size=batch_size,  # 批大小
            center=center,  # 中心
            lo=lo,  # 下界
            hi=hi,  # 上界
            band_xyz=band_xyz,  # 带宽
            range_x=range_x,  # x 范围
            range_y=range_y,  # y 范围
            range_z=range_z,  # z 范围
            clamp=clamp,  # 是否夹紧
        )  # 采样完成
        return _maybe_1d(pos, return_1d)  # 按需压成一维

    pos = _sample_xyz_from_band(  # 按中心带采样
        batch_size=batch_size,  # 批大小
        center=center,  # 中心
        lo=lo,  # 下界
        hi=hi,  # 上界
        band_xyz=band_xyz,  # 带宽
        mode=mode,  # 采样模式
        clamp=clamp,  # 是否夹紧
    )  # 采样完成
    return _maybe_1d(pos, return_1d)  # 按需压成一维


def sample_around_point_xy(  # 在任意 XY 锚点附近采样，z 固定
    anchor_xy: TensorLike,  # 锚点 XY
    *,  # 关键字参数
    band_xy: float | Sequence[float],  # XY 半宽
    z: float,  # 固定 z
    mode: str = "square",  # 采样模式
    env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
    clamp_to: AABB | None = None,  # 可选夹紧盒
) -> torch.Tensor:  # 返回 (3,) 或 (B,3)
    """Sample around an arbitrary XY anchor with a given band; Z fixed.

    Internally uses TwoDPosRandomizer to generate XY.

    Args:
        anchor_xy: Value (2,) center [x, y] in meters.
        band_xy: Scalar or (bx, by) half-widths in meters.
        z: Fixed z value in meters.
        mode: Value "square" or "circle" (area-uniform disk/ellipse).
        env_idx: Optional subset of env indices to produce (B, 3) output.
        clamp_to: Optional AABB to clamp outputs into.

    Returns:
        torch.Tensor: (3,) if single-env/no subset; otherwise (B, 3).
    """
    # wide ranges; we rely on band sampling, then optionally clamp
    r2d = TwoDPosRandomizer(x_range=(-1e3, 1e3), y_range=(-1e3, 1e3), z=z)  # 构造二维随机器，范围仅为占位
    return r2d.sample(  # 在锚点带内采样
        env_idx=env_idx,  # 环境子集
        around_xy=anchor_xy,  # XY 锚点
        band_xy=band_xy,  # XY 半宽
        mode=mode,  # 采样模式
        clamp_to=clamp_to,  # 可选夹紧
        z=z,  # 固定 z
    )  # 采样完成


def sample_in_aabb_center_xy_band(  # 在 AABB 中心附近按 XY 带采样
    box: AABB,  # 包围盒
    *,  # 关键字参数
    band_xy: float | Sequence[float],  # XY 半宽
    mode: str = "square",  # 采样模式
    z: str | float = "center",  # z 选择方式或固定值
    z_range: tuple[float, float] | None = None,  # z 均匀采样范围
    env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
    margin: float | Sequence[float] = 0.0,  # 边界收缩量
) -> torch.Tensor:  # 返回 (3,) 或 (B,3)
    """Sample around the AABB center in XY with a band.

    Batch semantics:
    - If get_n_envs() == 1 and env_idx is None, returns a tensor with shape (3,).
    - Otherwise returns a tensor with shape (B, 3), where B is len(env_idx) (if
      provided) or get_n_envs().

    Args:
        box: AABB region to sample within (world frame).
        band_xy: Scalar or (bx, by) half-widths in meters around the AABB center.
        mode: Value "square" (uniform in rectangle) or "circle" (area-uniform ellipse).
        z: One of: float: fixed z height. "center": use the (margin-adjusted) AABB center z. "uniform": uniform z in z_range (or the margin-adjusted box z-range).
        z_range: Optional (z_low, z_high) if z == "uniform".
        env_idx: Optional subset of env indices; controls batch size and 1D/2D return.
        margin: Shrink AABB by this margin before sampling (scalar or (mx, my, mz)).

    Returns:
        torch.Tensor: Sampled position(s) on box.device, shape (3,) or (B, 3).
    """
    dev = box.device  # 包围盒所在设备
    lo, hi, center = _shrink_aabb_for_margin(box, margin)  # 计算收缩边界与中心

    # Z selection
    if isinstance(z, (int, float)):  # z 为固定数值
        z_val: float | None = float(z)  # 固定 z 值
        z_vec: torch.Tensor | None = None  # 不使用逐样本 z
    elif isinstance(z, str) and z.lower() == "center":  # z 取中心高度
        z_val, z_vec = float(center[2]), None  # 用中心 z
    elif isinstance(z, str) and z.lower() == "uniform":  # z 在范围内均匀采样
        zl, zh = (  # 确定 z 范围
            (float(lo[2]), float(hi[2]))  # 缺省用收缩后盒子 z 范围
            if z_range is None  # 未提供 z_range 时
            else (z_range[0], z_range[1])  # 否则用显式范围
        )  # 范围确定
        batch_size, _ = _resolve_batch_size_and_return_1d(env_idx)  # 解析批大小
        z_vec = zl + torch.rand(batch_size, device=dev) * (zh - zl)  # 逐样本均匀 z
        z_val = None  # 不使用统一 z
    else:  # 非法 z 参数
        raise ValueError("z must be a float, 'center', or 'uniform'.")  # 抛出错误

    # XY via TwoDPosRandomizer (uniform in square; or area-uniform ellipse when mode='circle')
    r2d = TwoDPosRandomizer(  # 构造二维随机器
        (float(lo[0]), float(hi[0])),  # x 范围
        (float(lo[1]), float(hi[1])),  # y 范围
        z=float(center[2]),  # 缺省 z 用中心
    )  # 构造完成

    if z_vec is None:  # 统一 z 的情况
        pos = r2d.sample(  # 采样 XY 与固定 z
            env_idx=env_idx,  # 环境子集
            around_xy=center[:2],  # XY 中心
            band_xy=band_xy,  # XY 半宽
            mode=mode,  # 采样模式
            z=z_val,  # 固定 z
        )  # 采样完成
    else:  # 逐样本 z 的情况
        tmp = r2d.sample(  # 先采样 XY
            env_idx=env_idx,  # 环境子集
            around_xy=center[:2],  # XY 中心
            band_xy=band_xy,  # XY 半宽
            mode=mode,  # 采样模式
            z=float(center[2]),  # 占位 z，稍后覆盖
        )  # 采样完成
        tmp = tmp if tmp.ndim == 2 else tmp.unsqueeze(0)  # 统一成二维
        tmp[:, 2] = z_vec  # 覆盖 z 列
        pos = tmp  # 更新结果

    # Final clamp into the valid box
    pos = torch.minimum(torch.maximum(pos, lo), hi)  # 夹回有效盒
    return _maybe_1d(pos, _resolve_batch_size_and_return_1d(env_idx)[1])  # 按需压成一维


def sample_xy_k_noncolliding(  # 采样 K 个两两 XY 间距满足约束的位置
    box: AABB,  # 工作空间包围盒
    *,  # 关键字参数
    k: int,  # 位置个数
    band_xy: float | Sequence[float],  # XY 半宽
    z: float | str = "center",  # z 选择方式
    min_sep: float,  # 最小间距
    max_sep: float = math.inf,  # 最大间距
    env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
    mode: str = "square",  # 采样模式
    margin: float | Sequence[float] = 0.0,  # 边界收缩量
    max_tries: int = 12,  # 最大重采样轮数
) -> tuple[torch.Tensor, ...]:  # 返回 K 个位置
    """Return K planar placements around the AABB center with pairwise XY >= min_sep.

        Uses TwoDPosRandomizer; preserves (3,) vs (B,3) semantics per env_idx/get_n_envs.

    Args:
        box: Workspace bounds to sample within.
        k: Number of planar placements to sample.
        band_xy: XY sampling band around the box center.
        z: Fixed Z coordinate for sampled placements. Defaults to "center".
        min_sep: Minimum pairwise XY separation.
        max_sep: Maximum pairwise XY separation. Defaults to math.inf.
        env_idx: Environment indices to reset or sample. Defaults to None.
        mode: Sampling mode name. Defaults to "square".
        margin: Margin applied to workspace bounds. Defaults to 0.0.
        max_tries: Maximum rejection-sampling attempts. Defaults to 12.
    """
    if k < 1:  # 数量必须为正
        raise ValueError("k must be >= 1")  # 抛出错误

    dev = box.device  # 设备
    _, return_1d = _resolve_batch_size_and_return_1d(env_idx)  # 取返回维度

    lo, hi, _ = _shrink_aabb_for_margin(box, margin)  # 收缩边界

    def _sample_positions(env_subset=None) -> torch.Tensor:  # 局部采样函数
        positions = sample_in_aabb_center_xy_band(  # 调用中心带采样
            box,  # 包围盒
            band_xy=band_xy,  # XY 半宽
            mode=mode,  # 采样模式
            z=z,  # z 选择
            env_idx=env_subset,  # 子集
            margin=margin,  # 边距
        )  # 采样完成
        return positions.reshape(-1, 3)  # 统一成 (N,3)

    poses = [_sample_positions(env_idx) for _ in range(k)]  # 采样 K 个位置

    bad = _xy_collision_mask(  # 初始碰撞掩码
        poses,  # 位置列表
        min_sep=min_sep,  # 最小间距
        max_sep=max_sep,  # 最大间距
        device=dev,  # 设备
    )  # 掩码计算完成
    tries = 0  # 已重采样轮数
    while bad.any().item() and tries < max_tries:  # 存在坏样本且未超轮数
        idx = bad.nonzero(as_tuple=False).squeeze(1)  # 坏样本索引
        for i in range(k):  # 重采样每个位置
            poses[i][idx] = _sample_positions(idx)  # 仅重采样坏行
        bad = _xy_collision_mask(  # 重新检查碰撞
            poses,  # 位置列表
            min_sep=min_sep,  # 最小间距
            max_sep=max_sep,  # 最大间距
            device=dev,  # 设备
        )  # 掩码更新
        tries += 1  # 轮数递增

    if bad.any().item():  # 重采样后仍有坏样本
        idx = bad.nonzero(as_tuple=False).squeeze(1)  # 坏样本索引
        jitter = (torch.rand(idx.numel(), k, 2, device=dev) * 2 - 1) * (0.25 * min_sep)  # 小幅抖动
        for i in range(k):  # 对每个位置施加抖动
            poses[i][idx, :2] += jitter[:, i, :]  # 仅扰动 XY
            poses[i][idx] = torch.minimum(torch.maximum(poses[i][idx], lo), hi)  # 夹回边界

    return tuple(p.squeeze(0) if (return_1d and p.shape[0] == 1) else p for p in poses)  # 按需压成一维


def sampler_in_aabb(  # 包装采样器，使其输出落在 AABB 内
    base_sampler: Callable[..., torch.Tensor],  # 底层采样器
    box: AABB,  # 约束包围盒
    *,  # 关键字参数
    policy: str = "rejection",  # 约束策略
    max_tries: int = 64,  # 拒绝采样的最大轮数
) -> Callable[..., torch.Tensor]:  # 返回包装后的采样器
    """Wrap a sampler so its outputs lie within an AABB.

    The wrapper preserves batch semantics:
    - If the underlying sampler returns (3,) and get_n_envs() == 1, the wrapper
      returns (3,).
    - If env_idx is provided, the wrapper returns (B, 3).

    Args:
        base_sampler: Callable returning (3,) or (B, 3) torch tensors; should accept env_idx=... in its kwargs to control the batch size.
        box: AABB to enforce.
        policy: One of: "rejection" (default): resample out-of-box rows up to max_tries, then clamp any remaining offenders. "clamp": always clamp outputs to the box.
        max_tries: Maximum resampling rounds for "rejection".

    Returns:
        Callable[..., torch.Tensor]: A new sampler with the same signature as base_sampler.

    Example:
        >>> r3d = ThreeDPosRandomizer(x_range=(0,1), y_range=(0,1), z_range=(0,1))
        >>> safe = sampler_in_aabb(r3d.sample, box, policy="rejection")
        >>> P = safe(env_idx=[0, 1, 2])  # (3, 3)
    """
    policy = policy.lower()  # 统一小写
    if policy not in ("rejection", "clamp"):  # 校验策略名
        raise ValueError("policy must be 'rejection' or 'clamp'")  # 抛出错误

    def _wrapped(*args, **kwargs) -> torch.Tensor:  # 包装后的调用入口
        dev = box.device  # 设备
        batch_size, return_1d = _resolve_batch_size_and_return_1d(  # 解析批大小
            kwargs.get("env_idx"),  # 从关键字参数取环境子集
        )  # 解析完成

        if policy == "rejection":  # 拒绝采样策略
            pos = base_sampler(*args, **kwargs)  # 首次采样
            pos = (  # 统一为张量
                pos  # 已是张量时保持
                if torch.is_tensor(pos)  # 张量判断
                else torch.as_tensor(pos, dtype=torch.float32, device=dev)  # 其他类型转张量
            )  # 转换完成
            pos = pos.reshape(batch_size, 3)  # 规范成 (B,3)
            mask = ~box.contains(pos)  # 越界掩码
            tries = 0  # 重采样轮数
            while mask.any().item() and tries < max_tries:  # 有越界且未超轮数
                resamp = base_sampler(*args, **kwargs)  # 重新采样
                resamp = (  # 统一为张量
                    resamp  # 已是张量时保持
                    if torch.is_tensor(resamp)  # 张量判断
                    else torch.as_tensor(resamp, dtype=torch.float32, device=dev)  # 其他类型转张量
                )  # 转换完成
                resamp = resamp.reshape(batch_size, 3)  # 规范形状
                pos[mask] = resamp[mask]  # 仅替换越界行
                mask = ~box.contains(pos)  # 更新越界掩码
                tries += 1  # 轮数递增
            if mask.any().item():  # 仍有越界时
                pos = box.clamp(pos)  # 夹入包围盒
            return _maybe_1d(pos, return_1d)  # 按需压成一维

        # clamp policy
        pos = base_sampler(*args, **kwargs)  # 采样
        pos = (  # 统一为张量
            pos  # 已是张量时保持
            if torch.is_tensor(pos)  # 张量判断
            else torch.as_tensor(pos, dtype=torch.float32, device=dev)  # 其他类型转张量
        )  # 转换完成
        pos = box.clamp(pos.reshape(batch_size, 3))  # 直接夹入包围盒
        return _maybe_1d(pos, return_1d)  # 按需压成一维

    return _wrapped  # 返回包装器


def sample_index(  # 按环境采样整数索引
    choices: range | tuple[int, int] | Sequence[int] | torch.Tensor,  # 候选范围或列表
    env_idx: Sequence[int] | torch.Tensor | None = None,  # 环境子集
) -> torch.Tensor:  # 返回 int64 索引张量
    """Sample integer indices per environment.

    Args:
        choices: One of: range(start, stop[, step]) (samples from that range) (low, high) integer tuple (samples uniformly from [low, high)) Sequence / 1D tensor of explicit integer choices.
        env_idx: Optional subset of env indices being reset. If provided, the batch size is len(env_idx) and the output is always 2D.

    Returns:
        torch.Tensor: torch.int64 tensor of sampled indices with shape:
            - (1,) if env_idx is None and get_n_envs() == 1
            - (B, 1) otherwise

    Raises:
        ValueError: If choices is empty or invalid.
        TypeError: If (low, high) are not integers.
    """
    if env_idx is not None:  # 有环境子集时
        batch_size = int(torch.as_tensor(env_idx).numel())  # 批大小为子集元素数
        return_scalar_1d = False  # 始终二维返回

    else:  # 无子集时
        batch_size = int(get_n_envs())  # 批大小为全局环境数
        return_scalar_1d = batch_size == 1  # 单环境返回 (1,)

    if isinstance(choices, range):  # range 候选
        n_choices = len(choices)  # 候选个数
        if n_choices <= 0:  # 空范围
            raise ValueError("empty range")  # 抛出错误
        idx = torch.randint(0, n_choices, (batch_size,))  # 随机位置
        vals = choices.start + idx * choices.step  # 映射回 range 值
        vals = torch.as_tensor(vals, dtype=torch.int64)  # 转 int64

    elif isinstance(choices, tuple) and len(choices) == 2:  # (low, high) 元组
        low, high = choices  # 解包上下限
        if not (isinstance(low, int) and isinstance(high, int)):  # 必须是整数
            raise TypeError("(low, high) must be ints")  # 抛出类型错误
        if high <= low:  # 区间必须非空
            raise ValueError("need high > low for [low, high)")  # 抛出错误
        vals = torch.randint(low, high, (batch_size,), dtype=torch.int64)  # 半开区间均匀采样

    else:  # 显式候选序列
        arr = torch.as_tensor(choices, dtype=torch.int64)  # 转 int64 数组
        if arr.ndim != 1:  # 非一维时
            arr = arr.flatten()  # 拉平
        if arr.numel() == 0:  # 空候选
            raise ValueError("empty choices")  # 抛出错误
        idx = torch.randint(0, arr.numel(), (batch_size,))  # 随机位置
        vals = arr[idx]  # 取对应候选值

    return (  # 输出维度整理
        vals.view(  # 单环境时
            1,  # 形状 (1,)
        )  # view 完成
        if return_scalar_1d  # 单环境分支
        else vals.view(batch_size, 1)  # 其余为 (B,1)
    )  # 返回
