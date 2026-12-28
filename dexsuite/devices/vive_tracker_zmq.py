"""Compatibility exports for the Vive tracker ZMQ bridge."""
# 中文释义：Vive 追踪器 ZMQ 桥接模块的兼容性再导出。

from __future__ import annotations  # 启用延迟注解求值

from .vive_tracker import (  # 从主追踪器模块再导出两个类
    ViveTrackerZMQServer,  # 追踪器 ZMQ 发布服务器
    ZMQViveTracker,  # 基于 ZMQ 的追踪器读取器
)  # 导入结束

__all__ = [  # 定义本模块对外公开的符号列表
    "ViveTrackerZMQServer",  # 追踪器 ZMQ 服务器
    "ZMQViveTracker",  # ZMQ 追踪器读取器
]  # 列表结束
