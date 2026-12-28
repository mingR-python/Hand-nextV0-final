# 模块说明：DexSuite 环境的配置选项。
"""Configuration options for DexSuite environments."""

from .camera import CamerasOptions, DynamicCamOptions, StaticCamOptions  # 导入相机相关选项类
from .env import EnvOptions  # 导入环境总选项类
from .layout import LayoutOptions, PoseOptions  # 导入布局与位姿选项类
from .robot import AABBOptions, ArmOptions, ControllerOptions, RobotOptions  # 导入机器人相关选项类
from .sim import SimOptions  # 导入仿真选项类

__all__ = [  # 定义本包对外公开的符号列表
    "AABBOptions",  # 轴对齐包围盒选项
    "ArmOptions",  # 单臂选项
    "CamerasOptions",  # 相机总选项
    "ControllerOptions",  # 控制器选项
    "DynamicCamOptions",  # 动态相机选项
    "EnvOptions",  # 环境总选项
    "LayoutOptions",  # 布局选项
    "PoseOptions",  # 位姿选项
    "RobotOptions",  # 机器人总选项
    "SimOptions",  # 仿真选项
    "StaticCamOptions",  # 静态相机选项
]
