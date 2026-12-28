"""Franka Emika Panda model with an integrated 2F gripper.

This module provides a single, integrated manipulator model that includes both
the 7-DoF Panda arm and its 2-DoF parallel gripper in one MJCF file.
"""
# 模块文档字符串：带一体化 2 指夹爪的 Franka Panda 模型；在同一 MJCF 中包含 7 自由度手臂与 2 自由度夹爪。

from __future__ import annotations  # 启用延迟注解求值

from typing import ClassVar  # 提供类变量注解类型

import torch  # 导入 PyTorch 张量计算

from dexsuite.core.components import IntegratedManipulatorModel  # 导入一体化机械臂模型基类
from dexsuite.core.registry import register_manipulator  # 导入机械臂注册装饰器
from dexsuite.utils.models_utils import package_asset_path  # 导入包内资源路径解析函数


@register_manipulator("franka_with_gripper")  # 以 "franka_with_gripper" 之名注册该机械臂模型
class FrankaWithGripper(IntegratedManipulatorModel):  # 定义带内置夹爪的 Franka 模型类
    """Represent the Franka Emika Panda manipulator with its built-in gripper.

    The total DoF count includes the arm and parallel gripper, while `home_q`
    contains the arm-only home pose selected by `control_dofs_index`. The
    gripper joints use explicit full-entity DoF indices.
    """
    # 中文释义：表示带内置夹爪的 Franka Panda；总自由度为手臂加夹爪，home_q 仅含手臂位姿，夹爪使用显式全实体自由度索引。

    model_path: str = package_asset_path(__package__, "panda.xml")  # 模型文件路径
    dof: int = 9  # 总自由度数量（7 手臂 + 2 夹爪）

    root_link: str = "link0"  # 根连杆名称
    end_link: str = "link7"  # 末端连杆名称

    control_dofs_index: ClassVar[list[int]] = [0, 1, 2, 3, 4, 5, 6]  # 手臂受控自由度索引
    home_q: torch.Tensor = torch.tensor(  # 手臂初始关节角（7 维，弧度）
        [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, -0.785],  # 各关节初始角
        dtype=torch.float32,  # 浮点精度
    )
    builtin_gripper_dof: int = 2  # 内置夹爪自由度数量（2 个）
    builtin_gripper_control_dofs_index: ClassVar[list[int]] = [7, 8]  # 内置夹爪受控自由度索引
    builtin_gripper_root_link: str = "hand"  # 内置夹爪根连杆
    builtin_gripper_q_lo: torch.Tensor = torch.tensor([0.0, 0.0], dtype=torch.float32)  # 内置夹爪关节角下限（弧度）
    builtin_gripper_q_hi: torch.Tensor = torch.tensor(  # 内置夹爪关节角上限（弧度）
        [0.04, 0.04],  # 各关节上限
        dtype=torch.float32,  # 浮点精度
    )
    builtin_gripper_home_q: torch.Tensor = torch.tensor(  # 内置夹爪初始关节角（弧度）
        [0.04, 0.04],  # 各关节初始角
        dtype=torch.float32,  # 浮点精度
    )
    builtin_gripper_tcp_pose: torch.Tensor | None = None  # 内置夹爪 TCP 位姿（未指定则为 None）
