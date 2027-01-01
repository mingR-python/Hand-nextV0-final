"""Build Gymnasium spaces for torch-backed observations and actions."""
# 中文释义：为基于 torch 的观测与动作构建 Gymnasium 空间。

from __future__ import annotations  # 启用延迟注解求值

import math  # 数学函数库
from collections.abc import Iterable  # 可迭代对象抽象基类
from typing import Any  # 任意类型占位

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算库
from gymnasium import spaces  # Gymnasium 空间定义


def _box_value(value: Any, dtype: type[np.generic], shape: tuple[int, ...] | None) -> Any:  # 把边界值统一转换为 Box 可用形式
    # 将标量/张量/序列统一转换为 Box 所需的边界值
    if shape is not None and isinstance(value, int | float):  # 标量且指定了形状
        return value  # 直接返回标量（Gymnasium 会广播）
    if torch.is_tensor(value):  # 若为 torch 张量
        return value.detach().cpu().numpy().astype(dtype, copy=False)  # 分离梯度搬到 CPU 并转目标 dtype
    return np.asarray(value, dtype=dtype)  # 其他情况转 numpy 数组


def _make_box(  # 内部 Box 构造器
    low: Any,  # 下界
    high: Any,  # 上界
    *,  # 以下为仅关键字参数
    shape: tuple[int, ...] | None = None,  # 空间形状
    dtype: type[np.generic] = np.float32,  # 数据类型，默认 float32
) -> spaces.Box:  # 返回 Gymnasium Box
    """Create a Gymnasium Box while accepting Torch tensors."""
    # 中文释义：创建 Gymnasium Box，同时接受 torch 张量作为边界。
    return spaces.Box(  # 构造 Box 空间
        low=_box_value(low, dtype, shape),  # 转换下界
        high=_box_value(high, dtype, shape),  # 转换上界
        shape=shape,  # 指定形状
        dtype=dtype,  # 指定数据类型
    )  # Box 构造结束


def float_box(  # 创建 float32 Box
    low: Any,  # 下界
    high: Any,  # 上界
    *,  # 以下为仅关键字参数
    shape: tuple[int, ...] | None = None,  # 空间形状
) -> spaces.Box:  # 返回 float32 Box
    """Create a float32 Gymnasium Box from scalar, sequence, or Torch bounds.

    Args:
        low: Lower bound for the created space.
        high: Upper bound for the created space.
        shape: Shape for the created space. Defaults to None.
    """
    # 中文释义：由标量、序列或 torch 边界创建 float32 的 Gymnasium Box。
    return _make_box(low, high, shape=shape, dtype=np.float32)  # 以 float32 调用内部构造


def uint8_box(low: int, high: int, *, shape: tuple[int, ...]) -> spaces.Box:  # 创建 uint8 图像 Box
    """Create a uint8 image Gymnasium Box.

    Args:
        low: Lower bound for the created space.
        high: Upper bound for the created space.
        shape: Shape for the created space.
    """
    # 中文释义：创建 uint8 图像类型的 Gymnasium Box。
    return _make_box(low, high, shape=shape, dtype=np.uint8)  # 以 uint8 调用内部构造


def int32_box(low: int, high: int, *, shape: tuple[int, ...]) -> spaces.Box:  # 创建 int32 Box
    """Create an int32 Gymnasium Box.

    Args:
        low: Lower bound for the created space.
        high: Upper bound for the created space.
        shape: Shape for the created space.
    """
    # 中文释义：创建 int32 类型的 Gymnasium Box。
    return _make_box(low, high, shape=shape, dtype=np.int32)  # 以 int32 调用内部构造


def dict_to_space(tree: Any, bound: float = math.inf) -> spaces.Space:  # 递归把嵌套原型转为空间
    """Recursively convert a nested observation prototype to Gymnasium spaces.

    Args:
        tree: Nested observation prototype to convert.
        bound: Finite fallback bound for floating values. Defaults to math.inf.
    """
    # 中文释义：递归地把嵌套观测原型转换为 Gymnasium 空间。
    if isinstance(tree, dict):  # 若为字典
        return spaces.Dict({key: dict_to_space(value, bound) for key, value in tree.items()})  # 递归转换每个值并包成 Dict 空间
    if torch.is_tensor(tree):  # 若为 torch 张量
        return float_box(-bound, bound, shape=tuple(tree.shape))  # 按张量形状生成 float Box

    tensor = torch.as_tensor(tree, dtype=torch.float32)  # 其他序列转 float32 张量以获取形状
    return float_box(-bound, bound, shape=tuple(tensor.shape))  # 按形状生成 float Box


def box_numel(space: spaces.Box) -> int:  # 返回 Box 展平元素数
    """Return the flattened number of values in a Gymnasium Box.

    Args:
        space: Gymnasium box space to inspect.
    """
    # 中文释义：返回 Gymnasium Box 展平后的元素个数。
    return int(math.prod(space.shape))  # 计算形状各维乘积


def _flat_box_bounds(space: spaces.Box) -> tuple[torch.Tensor, torch.Tensor]:  # 返回展平的上下界张量
    """Return flattened float32 low/high tensors for a Gymnasium Box."""
    # 中文释义：返回 Gymnasium Box 展平后的 float32 上/下界张量。
    low = torch.as_tensor(space.low, dtype=torch.float32).reshape(-1)  # 下界转张量并展平
    high = torch.as_tensor(space.high, dtype=torch.float32).reshape(-1)  # 上界转张量并展平
    return low, high  # 返回展平边界


def concat_box_bounds(boxes: Iterable[spaces.Box]) -> tuple[torch.Tensor, torch.Tensor]:  # 拼接多个 Box 的边界
    """Concatenate flattened bounds from multiple Gymnasium boxes.

    Args:
        boxes: Box spaces whose bounds should be concatenated.
    """
    # 中文释义：拼接多个 Gymnasium Box 的展平边界。
    lows: list[torch.Tensor] = []  # 下界张量列表
    highs: list[torch.Tensor] = []  # 上界张量列表
    for box in boxes:  # 遍历每个 Box
        low, high = _flat_box_bounds(box)  # 取该 Box 展平边界
        lows.append(low)  # 收集下界
        highs.append(high)  # 收集上界
    return torch.cat(lows, dim=0), torch.cat(highs, dim=0)  # 沿第 0 维拼接并返回


def frame_to_tensor(frame: Any) -> torch.Tensor:  # 渲染帧转连续张量
    """Convert a rendered frame to a contiguous Torch tensor.

    Args:
        frame: Rendered frame to convert.
    """
    # 中文释义：把渲染帧转换为连续内存的 torch 张量。
    if torch.is_tensor(frame):  # 若已是张量
        return frame.contiguous()  # 转为连续内存布局
    if isinstance(frame, np.ndarray):  # 若为 numpy 数组
        return torch.from_numpy(np.ascontiguousarray(frame))  # 先转连续再共享内存转张量
    return torch.as_tensor(frame).contiguous()  # 其他类型直接转张量并连续化
