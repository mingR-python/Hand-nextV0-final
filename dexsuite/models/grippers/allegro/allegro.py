"""Define left and right Allegro Hand gripper models."""
# 模块文档字符串：定义左右手 Allegro Hand 夹爪模型

from __future__ import annotations  # 启用延迟注解求值

import torch  # 导入 PyTorch 张量计算

from dexsuite.core.components import GripperModel  # 导入夹爪模型基类
from dexsuite.core.registry import register_gripper  # 导入夹爪注册装饰器
from dexsuite.utils.models_utils import package_asset_path  # 导入包内资源路径解析函数


class _AllegroBase(GripperModel):  # Allegro 夹爪公共基类（未注册）
    """Provide shared Allegro hand settings."""
    # 中文释义：提供 Allegro 手的公共设置

    dof: int = 16  # 自由度数量（16 个关节）
    root_link: str = "palm"  # 根连杆名称（手掌）
    tcp_pose: torch.Tensor = torch.tensor(  # 工具中心点（TCP）位姿
        [0.06, 0.0, 0.02, 0.0, torch.pi, torch.pi / 2],  # 位置（米）与欧拉角（弧度）
        dtype=torch.float32,  # 浮点精度
    )

    home_q: torch.Tensor = torch.tensor(  # 初始关节角（16 维，弧度）
        [
            0.0,  # 关节 0 初始角
            0.0,  # 关节 1 初始角
            0.0,  # 关节 2 初始角
            0.0,  # 关节 3 初始角
            0.0,  # 关节 4 初始角
            0.0,  # 关节 5 初始角
            0.0,  # 关节 6 初始角
            0.0,  # 关节 7 初始角
            0.0,  # 关节 8 初始角
            0.0,  # 关节 9 初始角
            0.0,  # 关节 10 初始角
            0.0,  # 关节 11 初始角
            0.0,  # 关节 12 初始角
            0.0,  # 关节 13 初始角
            0.0,  # 关节 14 初始角
            0.0,  # 关节 15 初始角
        ],
        dtype=torch.float32,  # 浮点精度
    )


@register_gripper("allegro_right")  # 以 "allegro_right" 注册
@register_gripper("allegro")  # 同时以默认名 "allegro" 注册
class AllegroRight(_AllegroBase):  # 右手 Allegro 夹爪模型类
    """Represent the right Allegro Hand gripper."""
    # 中文释义：表示右手 Allegro Hand 夹爪

    model_path = package_asset_path(__package__, "right_hand.xml")  # 右手模型文件路径


@register_gripper("allegro_left")  # 以 "allegro_left" 注册
class AllegroLeft(_AllegroBase):  # 左手 Allegro 夹爪模型类
    """Represent the left Allegro Hand gripper."""
    # 中文释义：表示左手 Allegro Hand 夹爪

    model_path = package_asset_path(__package__, "left_hand.xml")  # 左手模型文件路径
