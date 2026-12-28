"""Define the Franka Emika Panda arm-only manipulator model."""
# 模块文档字符串：定义 Franka Emika Panda 仅手臂机械臂模型

from __future__ import annotations  # 启用延迟注解求值

import torch  # 导入 PyTorch 张量计算

from dexsuite.core.components import ModularManipulatorModel  # 导入模块化机械臂模型基类
from dexsuite.core.registry import register_manipulator  # 导入机械臂注册装饰器
from dexsuite.utils.models_utils import package_asset_path  # 导入包内资源路径解析函数


@register_manipulator("franka")  # 以 "franka" 之名注册该机械臂模型
class FrankaArm(ModularManipulatorModel):  # 定义 Franka Panda 仅手臂模型类
    """Represent the Franka Emika Panda arm-only manipulator."""
    # 中文释义：表示 Franka Emika Panda 仅手臂机械臂

    model_path: str = package_asset_path(__package__, "panda_nohand.xml")  # 模型文件路径
    dof: int = 7  # 自由度数量（7 个关节）

    root_link: str = "link0"  # 根连杆名称
    end_link: str = "attachment"  # 末端连杆名称（连接手爪处）

    home_q: torch.Tensor = torch.tensor(  # 初始关节角（7 维，弧度）
        [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, -0.785],  # 各关节初始角
        dtype=torch.float32,  # 浮点精度
    )
