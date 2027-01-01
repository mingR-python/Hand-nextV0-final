# 模块说明：面向用户的仿真配置选项。
"""User-facing simulation configuration options."""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from dataclasses import dataclass  # 导入数据类装饰器


@dataclass(slots=True)  # 使用 slots 的数据类（节省内存）
class SimOptions:  # 仿真参数选项类
    # 说明：属性 control_hz 为动作施加频率（Hz）；physics_substeps 为覆盖任务的积分子步数（None 用任务默认）；
    # performance_mode 为性能优化开关；precision 为 Genesis 浮点精度（进程级固定）。
    """User-configurable simulation parameters.

    Attributes:
        control_hz: The frequency (in Hz) at which control actions are applied.
        physics_substeps: Override the task's integration substeps, preserving
            its physical timestep and the control frequency; None uses task defaults.
        performance_mode: A flag to enable or disable performance-optimizing
            settings within the simulation.
        precision: Genesis floating-point precision, fixed for the process.
    """

    control_hz: int = 20  # 控制频率（Hz，默认 20）
    performance_mode: bool = False  # 性能优化模式（默认关闭）
    n_envs: int = 1  # 并行环境数量（默认 1）
    physics_substeps: int | None = None  # 物理子步覆盖（默认 None 用任务默认）
    precision: str = "32"  # 浮点精度（默认 "32" 位）

    def __post_init__(self) -> None:  # 构造后校验控制频率等参数
        """Validate the control frequency."""  # 说明：校验控制频率
        if self.precision not in ("32", "64"):  # 若精度不是 32 或 64
            raise ValueError("Sim.precision must be '32' or '64'.")  # 报精度错误
        if self.physics_substeps is not None and (isinstance(self.physics_substeps,bool) or not isinstance(self.physics_substeps,int) or self.physics_substeps<1):  # 若子步数非正或类型不对
            raise ValueError("Sim.physics_substeps must be a positive integer or None.")  # 报子步数错误
        if self.control_hz <= 0:  # 若控制频率非正
            raise ValueError("Sim.control_hz must be a positive integer.")  # 报控制频率错误
        if self.n_envs <= 0:  # 若环境数小于 1
            raise ValueError("Sim.n_envs must be >= 1.")  # 报环境数错误
