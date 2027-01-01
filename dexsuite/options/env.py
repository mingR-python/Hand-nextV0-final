# 模块说明：所有环境配置选项的顶层聚合器。
"""Top-level aggregator for all environment configuration options."""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from dataclasses import dataclass, field  # 导入数据类装饰器与字段工厂
from typing import Literal  # 导入字面量类型，用于渲染模式取值约束

from .camera import CamerasOptions  # 导入相机总选项类
from .layout import LayoutOptions  # 导入布局选项类
from .robot import RobotOptions  # 导入机器人总选项类
from .sim import SimOptions  # 导入仿真选项类

RenderMode = Literal["human", "rgb_array"] | None  # 渲染模式类型别名（"human"、"rgb_array" 或 None）


@dataclass(slots=True)  # 使用 slots 的数据类
class EnvOptions:  # 环境总选项类：将所有环境选项聚合为单个对象
    # 说明：该类便于把所有配置参数一并传给 dexsuite.make 函数。
    # 属性 sim 为仿真选项；layout 为机器人摆放与工作区选项；robot 为机器人硬件与控制器规格；
    # cameras 为相机配置与渲染模态；render_mode 为环境渲染模式。
    """Aggregate all environment options into a single object.

    This class provides a convenient way to pass all configuration parameters
    to the dexsuite.make function.

    Attributes:
        sim: Simulation-related options, like control frequency.
        layout: Robot placement and workspace options.
        robot: Robot hardware and controller specifications.
        cameras: Camera configurations and rendering modalities.
        render_mode: The rendering mode for the environment, if any.
    """

    sim: SimOptions = field(default_factory=SimOptions)  # 仿真选项（默认构造 SimOptions）
    layout: LayoutOptions = field(default_factory=LayoutOptions)  # 布局选项（默认构造 LayoutOptions）
    robot: RobotOptions = field(default_factory=RobotOptions)  # 机器人选项（默认构造 RobotOptions）
    cameras: CamerasOptions = field(default_factory=CamerasOptions)  # 相机选项（默认构造 CamerasOptions）
    render_mode: RenderMode = None  # 渲染模式（默认 None）
