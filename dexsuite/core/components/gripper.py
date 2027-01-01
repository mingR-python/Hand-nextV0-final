# 模块说明：定义夹爪与手部模型的元数据。
# 夹爪位姿使用米与弧度，TCP 位姿以 [x, y, z, roll, pitch, yaw] 表示（相对 root_link）；
# 可选的触觉元数据描述由 Genesis 接触力网格采样的连杆。
"""Define gripper and hand model metadata.

Gripper poses use meters and radians, with TCP poses represented as
`[x, y, z, roll, pitch, yaw]` relative to `root_link`. Optional tactile metadata
describes links sampled by Genesis contact-force grids.
"""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from collections.abc import Sequence  # 导入序列抽象基类，用于触觉连杆名注解

import torch  # 导入 PyTorch 张量库

from dexsuite.core.components.base import RigidBodyModel  # 导入刚体组件模型基类


class GripperModel(RigidBodyModel):  # 夹爪模型基类：表示机器手或平行夹爪模型
    # 说明：属性 root_link 为夹爪与机械臂连接的连杆名；tcp_pose 为相对 root_link 的 TCP 位姿；
    # open_q/closed_q 为张开/闭合关节位形；tactile 表示是否暴露触觉垫；
    # tactile_links 为暴露为触觉垫的连杆名；tactile_grid_size 为触觉力网格分辨率；tactile_point_distance 为采样点间距（米）。
    """Represent a robotic hand or parallel gripper model.

    Attributes:
        root_link: Link name where the gripper attaches to an arm.
        tcp_pose: TCP pose `[x, y, z, roll, pitch, yaw]` relative to `root_link`, or `None`.
        open_q: Open joint configuration as a `(dof,)` float32 tensor, or `None`.
        closed_q: Closed joint configuration as a `(dof,)` float32 tensor, or `None`.
        tactile: Whether the gripper exposes tactile pads.
        tactile_links: Link names to expose as tactile pads, or `None`.
        tactile_grid_size: Genesis force-grid resolution for each tactile pad, or `None`.
        tactile_point_distance: Spacing in meters between tactile sample points, or `None`.
    """

    root_link: str  # 夹爪与机械臂连接的根连杆名（类属性，子类必须定义）
    fixed_base: bool = False  # 夹爪基座不固定（默认浮动）
    tcp_pose: torch.Tensor | None = None  # TCP 位姿（可选）
    open_q: torch.Tensor | None = None  # 张开位形（可选）
    closed_q: torch.Tensor | None = None  # 闭合位形（可选）

    tactile: bool = False  # 是否暴露触觉垫（默认否）
    tactile_links: Sequence[str] | None = None  # 触觉垫连杆名（可选）
    tactile_grid_size: tuple[int, int, int] | None = None  # 触觉力网格分辨率（可选）
    tactile_point_distance: float | None = None  # 触觉采样点间距（米，可选）
