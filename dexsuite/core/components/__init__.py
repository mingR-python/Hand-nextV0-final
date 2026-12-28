# 模块说明：暴露机器人组件模型基类。
# 子模块 arm 定义机械臂模型基类；base 定义共享刚体组件基类；gripper 定义夹爪与手部模型基类；mount 定义机械臂到夹爪的安装座表示。
"""Expose robot component model base classes.

Submodules:
    arm: Manipulator model base classes.
    base: Shared rigid-body component base class.
    gripper: Gripper and hand model base class.
    mount: Arm-to-gripper mount representation.
"""

from .arm import IntegratedManipulatorModel, ModularManipulatorModel  # 导入一体化与模块化机械臂模型基类
from .gripper import GripperModel  # 导入夹爪模型基类
from .mount import GripperMount  # 导入安装座表示类

__all__ = [  # 定义本包对外公开的符号列表
    "GripperModel",  # 夹爪模型基类
    "GripperMount",  # 安装座类
    "IntegratedManipulatorModel",  # 一体化机械臂模型基类
    "ModularManipulatorModel",  # 模块化机械臂模型基类
]
