"""Expose Franka manipulator models.

Submodules:
    franka: Franka Panda arm-only model.
    franka_with_gripper: Franka Panda integrated-gripper model.
"""
# 模块文档字符串：暴露 Franka 机械臂模型；含仅手臂型号与带一体化夹爪型号。

from .franka import FrankaArm  # triggers decorator  从本包导入 Franka 手臂模型类（触发注册装饰器）
from .franka_with_gripper import FrankaWithGripper  # 导入带一体化夹爪的 Franka 模型类
