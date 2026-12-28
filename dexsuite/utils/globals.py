"""Manage process-local runtime state shared across DexSuite.

The global device and environment count are mutable process-level defaults used by controllers, models, and utilities. They are not thread-local, so concurrent simulations should set them deliberately before construction.
"""
# 中文释义：管理 DexSuite 共享的进程级运行时状态。全局设备与环境数为可变默认值，供控制器、模型与工具使用；并非线程本地，并发仿真应在构建前显式设置。

from __future__ import annotations  # 启用延迟注解求值

from dataclasses import dataclass  # 数据类装饰器

import torch  # PyTorch 张量计算库


@dataclass  # 标记为数据类
class _RuntimeState:  # 运行时状态容器
    device: torch.device  # 计算设备
    n_envs: int = 1  # 并行环境数（默认 1）


_STATE = _RuntimeState(  # 进程级全局状态实例
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),  # 有 CUDA 用 GPU，否则用 CPU
)  # 完成状态实例构造


def set_device(device: str | torch.device) -> None:  # 全局设置计算设备
    """Globally override the torch / Genesis device.

    Args:
        device: The new device to use (e.g., "cpu", "cuda:0", torch.device("cuda")).
    """
    # 中文释义：全局覆盖 torch / Genesis 使用的设备。
    _STATE.device = torch.device(device)  # 将输入转换为 torch.device 并写入全局状态


def get_device() -> torch.device:  # 获取全局计算设备
    """Return the global device used throughout DexSuite.

    Returns:
        The globally configured torch.device.
    """
    # 中文释义：返回 DexSuite 全局使用的设备。
    return _STATE.device  # 返回全局配置的 torch.device


def set_n_envs(n: int) -> None:  # 全局设置并行环境数
    """Globally override the number of parallel environments.

    Args:
        n: The new number of environments. Must be a positive integer.
    """
    # 中文释义：全局覆盖并行环境数。
    _STATE.n_envs = int(n)  # 转成整数并写入全局状态


def get_n_envs() -> int:  # 获取全局并行环境数
    """Return the global number of parallel environments.

    Returns:
        The globally configured integer number of environments.
    """
    # 中文释义：返回全局并行环境数。
    return _STATE.n_envs  # 返回全局配置的环境数
