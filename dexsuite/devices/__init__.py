"""Input device backends for teleoperation and data collection.

This package contains optional device readers (keyboard, SpaceMouse, Vive, ...).
Some backends depend on extra third-party packages and system drivers:

- Keyboard: pynput
- SpaceMouse:
  - Linux: evdev
  - macOS / Windows: hid (HIDAPI wrapper, see dexsuite[spacemouse])
- Vive:
  - openvr (SteamVR)
  - lighthouse / pysurvive
- Manus: websockets

Importing dexsuite.devices itself does not require these extras; modules are
imported lazily when you access their classes.
"""
# 中文释义：本包提供用于遥操作与数据采集的输入设备后端（键盘、SpaceMouse、Vive、Manus 等）。
# 部分后端依赖额外第三方包与系统驱动；直接导入 dexsuite.devices 本身并不要求安装这些扩展，
# 各子模块只会在访问对应类时才被惰性导入。

from __future__ import annotations  # 启用延迟注解求值（类型注解可写成前向引用字符串）

import importlib  # 标准库动态导入模块，用于惰性加载设备子模块
from typing import Any  # 引入 Any 类型标注

from .device import Device  # 导入设备基类，供包内类型标注与再导出使用

__all__ = [  # 定义本包对外公开的导出名称列表
    "BaseViveController",  # Vive 控制器基类
    "BaseViveTracker",  # Vive 追踪器基类
    "Device",  # 通用设备基类
    "Keyboard",  # 键盘输入设备
    "OpenVRViveController",  # 基于 OpenVR/SteamVR 的 Vive 控制器
    "OpenVRViveTracker",  # 基于 OpenVR/SteamVR 的 Vive 追踪器
    "Spacemouse",  # 3Dconnexion SpaceMouse 设备
    "SurviveViveController",  # 基于 libsurvive/pysurvive 的 Vive 控制器
    "SurviveViveTracker",  # 基于 libsurvive/pysurvive 的 Vive 追踪器
    "ViveController",  # Vive 控制器工厂函数
    "ViveControllerZMQServer",  # Vive 控制器 ZMQ 发布服务器
    "ViveTracker",  # Vive 追踪器工厂函数
    "ViveTrackerZMQServer",  # Vive 追踪器 ZMQ 发布服务器
    "ZMQViveController",  # 基于 ZMQ 的 Vive 控制器读取器
    "ZMQViveTracker",  # 基于 ZMQ 的 Vive 追踪器读取器
]

_LAZY: dict[str, str] = {  # 名称到所在模块的惰性映射表（访问时才导入对应子模块）
    "BaseViveController": f"{__name__}.vive_controller",  # 控制器基类位于 vive_controller 模块
    "BaseViveTracker": f"{__name__}.vive_tracker",  # 追踪器基类位于 vive_tracker 模块
    "Keyboard": f"{__name__}.keyboard",  # 键盘类位于 keyboard 模块
    "OpenVRViveController": f"{__name__}.vive_controller",  # OpenVR 控制器位于 vive_controller 模块
    "OpenVRViveTracker": f"{__name__}.vive_tracker",  # OpenVR 追踪器位于 vive_tracker 模块
    "Spacemouse": f"{__name__}.spacemouse",  # SpaceMouse 类位于 spacemouse 模块
    "SurviveViveController": f"{__name__}.vive_controller",  # Survive 控制器位于 vive_controller 模块
    "SurviveViveTracker": f"{__name__}.vive_tracker",  # Survive 追踪器位于 vive_tracker 模块
    "ViveController": f"{__name__}.vive_controller",  # 控制器工厂位于 vive_controller 模块
    "ViveControllerZMQServer": f"{__name__}.vive_controller",  # 控制器 ZMQ 服务器位于 vive_controller 模块
    "ViveTracker": f"{__name__}.vive_tracker",  # 追踪器工厂位于 vive_tracker 模块
    "ViveTrackerZMQServer": f"{__name__}.vive_tracker",  # 追踪器 ZMQ 服务器位于 vive_tracker 模块
    "ZMQViveController": f"{__name__}.vive_controller",  # ZMQ 控制器位于 vive_controller 模块
    "ZMQViveTracker": f"{__name__}.vive_tracker",  # ZMQ 追踪器位于 vive_tracker 模块
}


def __getattr__(name: str) -> Any:  # pragma: no cover
    # 模块级 __getattr__：当访问未定义的属性时被调用，用于惰性加载设备类
    mod_name = _LAZY.get(name)  # 在惰性映射表中查找该属性对应的模块名
    if mod_name is None:  # 若不在映射表中，说明该属性确实不存在
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")  # 抛出属性错误
    mod = importlib.import_module(mod_name)  # 动态导入对应子模块
    value = getattr(mod, name)  # 从子模块中取出目标对象
    globals()[name] = value  # cache for subsequent lookups：缓存到模块全局，避免重复导入
    return value  # 返回取出的对象


def __dir__() -> list[str]:  # pragma: no cover
    # 自定义 dir() 输出：合并当前全局变量与惰性映射表的所有键并排序
    return sorted(list(globals().keys()) + list(_LAZY.keys()))  # 返回排序后的名称列表
