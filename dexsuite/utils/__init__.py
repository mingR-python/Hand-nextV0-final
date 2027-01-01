"""Expose shared utility helpers for DexSuite.

This package keeps common helpers in one place and re-exports a small, stable surface area for device globals, randomizers, and math utilities.

Submodules:
    aabb: Torch axis-aligned bounding box utilities.
    action_utils: Action layout and dispatch helpers.
    globals: Process-local runtime defaults.
    lerobot_logger: LeRobot dataset logging integration.
    models_utils: Asset path resolution helpers.
    options_utils: YAML configuration loading helpers.
    orientation_utils: Quaternion and Euler angle conversion helpers.
    randomizers: Position and yaw sampling helpers.
    robot_utils: Genesis robot construction helpers.
    space_utils: Gymnasium space construction helpers.
    status: Console status display helpers.
    tactile_utils: Rigid tactile pad observation helpers.
    workspace_utils: Workspace AABB utilities.
"""
# 中文释义：对外暴露 DexSuite 的共享工具函数，集中导出设备全局量、随机化器与数学工具等稳定接口。

from __future__ import annotations  # 启用延迟注解求值（允许前向引用类型注解）

from .globals import get_device, get_n_envs, set_device, set_n_envs  # 导入进程级设备与环境数默认值访问器
from .models_utils import get_object_path, get_texture_paths  # 导入物体与纹理资源路径解析函数
from .options_utils import load_component_yaml  # 导入组件配置 YAML 加载函数
from .orientation_utils import quat_to_rpy, rpy_to_quat  # 导入四元数与欧拉角互转函数
from .randomizers import (  # 从随机化模块导入位置/偏航采样器
    ThreeDPosRandomizer,  # 三维盒内位置采样器
    TwoDPosRandomizer,  # 二维平面位置采样器
    YawRandomizer,  # 偏航角采样器
    sampler_in_aabb,  # 将采样器输出约束到 AABB 的包装器
)
from .space_utils import dict_to_space  # 导入观测原型转 Gymnasium 空间的函数


def get_robot_morph(*args, **kwargs):
    """Lazy import wrapper for dexsuite.utils.robot_utils.get_robot_morph.

        Importing dexsuite.utils should stay lightweight; Genesis is only needed when
        robot morphs are actually constructed.

    Args:
        args: Positional arguments forwarded to the wrapped helper.
        kwargs: Keyword arguments forwarded to the wrapped helper.
    """
    # 中文释义：延迟导入 robot_utils.get_robot_morph 的包装函数；仅在真正构造机器人形态时才加载 Genesis，保持包导入轻量。
    from .robot_utils import get_robot_morph as _get_robot_morph  # 首次调用时才导入底层实现

    return _get_robot_morph(*args, **kwargs)  # 透传参数并返回机器人形态


__all__ = [  # 定义 `from dexsuite.utils import *` 时导出的公开接口
    "ThreeDPosRandomizer",  # 三维位置采样器
    "TwoDPosRandomizer",  # 二维位置采样器
    "YawRandomizer",  # 偏航角采样器
    "dict_to_space",  # 观测转空间
    "get_device",  # 获取全局设备
    "get_n_envs",  # 获取全局环境数
    "get_object_path",  # 获取物体资源路径
    "get_robot_morph",  # 获取机器人形态
    "get_texture_paths",  # 获取纹理资源路径
    "load_component_yaml",  # 加载组件配置
    "quat_to_rpy",  # 四元数转欧拉角
    "rpy_to_quat",  # 欧拉角转四元数
    "sampler_in_aabb",  # AABB 约束采样包装器
    "set_device",  # 设置全局设备
    "set_n_envs",  # 设置全局环境数
]
