"""Expose the public DexSuite package API.

DexSuite imports bundled models and environments at package import time so
registry decorators populate the global registries. Device and environment-count
state is process-local and shared by the public helpers re-exported here.

Subpackages:
    controllers: Controller factories and built-in control modes.
    core: Robot components, registries, camera systems, and robot wrappers.
    environments: Registered simulation task environments.
    models: Robot, arena, object, and texture model assets.
    options: Dataclass-style configuration objects for environment creation.
    utils: Shared utility helpers for tensors, assets, logging, and display.
"""
# 模块功能：暴露 DexSuite 包的公共 API；导入时自动加载模型与环境以填充全局注册表。

from __future__ import annotations  # 启用延迟注解求值

import importlib  # 提供按名称动态导入模块的能力
import pkgutil  # 提供遍历包内子模块的能力

__version__ = "0.1.1"  # 包版本号
# ----------------------------------------------------------------------
# public surface (core functions)
# ----------------------------------------------------------------------
# 公共接口（核心函数）
from .api import make  # re-export  重导出环境构建函数 make

# ----------------------------------------------------------------------
# public surface (configuration options)
# These are imported from the subpackage to be available directly under dexsuite.
# ----------------------------------------------------------------------
# 公共接口（配置选项）：从子包导入以便直接在 dexsuite 下使用
from .options import (  # 从 options 子包导入各类配置选项
    AABBOptions,  # AABB 包围盒选项
    ArmOptions,  # 机械臂选项
    CamerasOptions,  # 相机组选项
    ControllerOptions,  # 控制器选项
    DynamicCamOptions,  # 动态相机选项
    EnvOptions,  # 环境选项
    LayoutOptions,  # 布局选项
    PoseOptions,  # 位姿选项
    RobotOptions,  # 机器人选项
    SimOptions,  # 仿真选项
    StaticCamOptions,  # 静态相机选项
)
from .utils import get_device, set_device  # 导入获取/设置全局计算设备的函数

__all__ = [  # 公共导出名列表
    "AABBOptions",  # AABB 包围盒选项
    "ArmOptions",  # 机械臂选项
    "CamerasOptions",  # 相机组选项
    "ControllerOptions",  # 控制器选项
    "DynamicCamOptions",  # 动态相机选项
    "EnvOptions",  # 环境选项
    "LayoutOptions",  # 布局选项
    "PoseOptions",  # 位姿选项
    "RobotOptions",  # 机器人选项
    "SimOptions",  # 仿真选项
    "StaticCamOptions",  # 静态相机选项
    "get_device",  # 获取全局计算设备
    "make",  # 环境构建函数
    "set_device",  # 设置全局计算设备
]


# ----------------------------------------------------------------------
# auto-import sub-packages so that the registries are populated
# ----------------------------------------------------------------------
# 自动导入子包以填充注册表
def _autoimport(pkg_name: str) -> None:  # 遍历导入包内所有子模块
    """Import every submodule under a package so decorators can register classes.

    Args:
        pkg_name: Fully qualified package name to walk.
    """
    # 中文释义：导入包下每个子模块，使装饰器能注册类。
    pkg = importlib.import_module(pkg_name)  # 先导入顶层包
    for mod in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):  # 遍历包内所有子模块
        importlib.import_module(mod.name)  # 逐个导入子模块以触发注册


_autoimport(__name__ + ".models")  # 自动导入 models 子包，填充机械臂/夹爪注册表
_autoimport(__name__ + ".environments")  # 自动导入 environments 子包，填充环境注册表
