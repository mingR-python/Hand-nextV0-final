"""Serializable specification for building and running DexSuite environments."""

from __future__ import annotations  # 启用延迟求值的注解，允许前向引用

import json  # JSON 序列化与反序列化
from dataclasses import dataclass, field  # 数据类装饰器与字段工厂
from pathlib import Path  # 文件路径操作
from typing import Any, Literal  # 任意类型与字面量类型

POSE_BACKEND_CONTROLLERS = frozenset(  # 支持可选位姿后端的控制器集合（不可变）
    {"osc_pose", "osc_pose_abs", "osc_pose_abs_quat", "ik_pose"},  # 这些控制器可以切换后端
)
POSE_BACKENDS = ("mink", "genesis_internal")  # 可选的位姿求解后端名称


def controller_supports_backend(controller: str | None) -> bool:  # 判断控制器是否支持切换位姿后端
    """Return whether a controller exposes selectable pose backends."""
    return str(controller or "") in POSE_BACKEND_CONTROLLERS  # 将空值安全转为字符串后判断是否在集合中


def arm_backend(arm: ArmSpec) -> str:  # 读取某条臂当前选择的位姿后端
    """Return the selected backend for an arm pose controller."""
    if not controller_supports_backend(arm.arm_control):  # 控制器不支持后端切换
        return ""  # 返回空字符串表示无后端
    backend = str(arm.arm_control_config.get("backend", POSE_BACKENDS[0]))  # 取配置中的后端，默认第一个
    return backend if backend in POSE_BACKENDS else POSE_BACKENDS[0]  # 非法值回退到第一个后端


def set_arm_backend(arm: ArmSpec, backend: str) -> None:  # 设置或清除某条臂的位姿后端
    """Set or clear backend config for an arm controller."""
    if not controller_supports_backend(arm.arm_control):  # 控制器不支持后端切换
        arm.arm_control_config.pop("backend", None)  # 移除可能残留的 backend 配置
        return  # 结束
    backend = str(backend)  # 统一转为字符串
    if backend not in POSE_BACKENDS:  # 若后端名非法
        backend = POSE_BACKENDS[0]  # 回退到第一个后端
    arm.arm_control_config["backend"] = backend  # 写入后端配置


@dataclass(slots=True)  # 使用带 __slots__ 的数据类以节省内存
class ArmSpec:  # 单条臂（单臂/左臂/右臂）的高层配置
    """High-level configuration for one arm (single, left, or right)."""

    manipulator: str  # 机械臂型号键
    gripper: str | None  # 夹爪型号键（可为空）
    arm_control: str  # 机械臂控制器名称
    gripper_control: str | None  # 夹爪控制器名称（可为空）
    arm_control_config: dict[str, Any] = field(default_factory=dict)  # 机械臂控制器参数，默认为空字典
    gripper_control_config: dict[str, Any] = field(default_factory=dict)  # 夹爪控制器参数，默认为空字典

    def to_dict(self) -> dict[str, Any]:  # 转为 JSON 兼容字典
        """Serialize the arm spec to a JSON-compatible dictionary."""
        return {  # 返回字段映射
            "manipulator": self.manipulator,  # 机械臂型号
            "gripper": self.gripper,  # 夹爪型号
            "arm_control": self.arm_control,  # 机械臂控制器
            "gripper_control": self.gripper_control,  # 夹爪控制器
            "arm_control_config": dict(self.arm_control_config),  # 控制器参数浅拷贝
            "gripper_control_config": dict(self.gripper_control_config),  # 夹爪参数浅拷贝
        }

    @classmethod  # 类方法：从字典构造实例
    def from_dict(cls, d: dict[str, Any]) -> ArmSpec:  # 从 JSON 兼容字典构建单臂规格
        """Build an arm spec from a JSON-compatible dictionary."""
        return cls(  # 构造实例
            manipulator=str(d["manipulator"]),  # 机械臂型号字符串
            gripper=None if d.get("gripper") is None else str(d["gripper"]),  # 夹爪可选，空则 None
            arm_control=str(d["arm_control"]),  # 机械臂控制器字符串
            gripper_control=(  # 夹爪控制器（可为空）
                None if d.get("gripper_control") is None else str(d["gripper_control"])  # 空则 None，否则字符串
            ),
            arm_control_config=dict(d.get("arm_control_config") or {}),  # 参数缺失时用空字典
            gripper_control_config=dict(d.get("gripper_control_config") or {}),  # 夹爪参数缺失时用空字典
        )


RobotType = Literal["single", "bimanual"]  # 机器人类型只允许单臂或双臂


@dataclass(slots=True)  # 带 __slots__ 的数据类
class BuilderSpec:  # 面向 dexsuite.make 的顶层、可 JSON 化规格
    """Top-level, JSON-friendly spec for dexsuite.make.

    Conventions:
        - cameras is None means use defaults (front + wrist).
        - cameras is [] means disable cameras (pass cameras=None to the API).
        - cameras is a non-empty list means use exactly those camera names.
    """

    task: str = "reach"  # 任务键，默认 reach
    type_of_robot: RobotType = "single"  # 机器人类型，默认单臂

    single: ArmSpec | None = None  # 单臂规格
    left: ArmSpec | None = None  # 左臂规格
    right: ArmSpec | None = None  # 右臂规格
    layout_preset: str | None = None  # 场景布局预设名称（可空）

    control_hz: int = 20  # 控制频率（Hz）
    n_envs: int = 1  # 并行环境数量
    performance_mode: bool = False  # 是否启用性能模式

    cameras: list[str] | None = None  # 相机列表：None 默认、[] 关闭、非空指定
    modalities: tuple[str, ...] = ("rgb",)  # 观测模态，默认 RGB
    render_mode: Literal["human", "rgb_array"] | None = "human"  # 渲染模式，默认可视化窗口
    input_device: str = "keyboard"  # 输入设备，默认键盘

    def to_dict(self) -> dict[str, Any]:  # 转为 JSON 兼容字典
        """Serialize the builder spec to a JSON-compatible dictionary."""
        return {  # 返回字段映射
            "task": self.task,  # 任务键
            "type_of_robot": self.type_of_robot,  # 机器人类型
            "single": None if self.single is None else self.single.to_dict(),  # 单臂规格递归序列化
            "left": None if self.left is None else self.left.to_dict(),  # 左臂规格递归序列化
            "right": None if self.right is None else self.right.to_dict(),  # 右臂规格递归序列化
            "layout_preset": self.layout_preset,  # 布局预设
            "control_hz": int(self.control_hz),  # 控制频率转整数
            "n_envs": int(self.n_envs),  # 环境数转整数
            "performance_mode": bool(self.performance_mode),  # 性能模式转布尔
            "cameras": self.cameras,  # 相机列表
            "modalities": list(self.modalities),  # 元组转为列表以便 JSON 化
            "render_mode": self.render_mode,  # 渲染模式
            "input_device": self.input_device,  # 输入设备
        }

    @classmethod  # 类方法：从字典构造实例
    def from_dict(cls, d: dict[str, Any]) -> BuilderSpec:  # 从 JSON 兼容字典构建构建器规格
        """Build a builder spec from a JSON-compatible dictionary."""
        return cls(  # 构造实例
            task=str(d["task"]),  # 任务键字符串
            type_of_robot=str(d["type_of_robot"]).lower(),  # type: ignore[arg-type]  # 类型转小写字符串
            single=None if d.get("single") is None else ArmSpec.from_dict(d["single"]),  # 单臂规格反序列化
            left=None if d.get("left") is None else ArmSpec.from_dict(d["left"]),  # 左臂规格反序列化
            right=None if d.get("right") is None else ArmSpec.from_dict(d["right"]),  # 右臂规格反序列化
            layout_preset=None  # 布局预设（可空）
            if d.get("layout_preset") is None  # 缺失时
            else str(d["layout_preset"]),  # 否则转字符串
            control_hz=int(d.get("control_hz", 20)),  # 控制频率，缺失默认 20
            n_envs=int(d.get("n_envs", 1)),  # 环境数，缺失默认 1
            performance_mode=bool(d.get("performance_mode", False)),  # 性能模式，缺失默认 False
            cameras=(None if d.get("cameras") is None else list(d.get("cameras"))),  # 相机列表，缺失则 None
            modalities=tuple(d.get("modalities") or ("rgb",)),  # 模态元组，缺失默认 ("rgb",)
            render_mode=d.get("render_mode"),  # 渲染模式原样读取
            input_device=str(d.get("input_device", "keyboard")),  # 输入设备，缺失默认 keyboard
        )

    def to_json(self, path: Path) -> None:  # 将规格写入格式化 JSON 文件
        """Write this builder spec to a formatted JSON file."""
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")  # 缩进 2、键排序并补换行

    @classmethod  # 类方法：从 JSON 文件读取
    def from_json(cls, path: Path) -> BuilderSpec:  # 从 JSON 文件构建规格
        """Read a builder spec from a JSON file."""
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))  # 读取 UTF-8 文本并解析为字典

    # --------------------------- DexSuite integration ---------------------------  # 以下为与 DexSuite 的集成部分
    def _to_arm_options(self, arm: ArmSpec):  # 将单臂规格转为 dexsuite 的 ArmOptions
        from dexsuite.options import ArmOptions, ControllerOptions  # 延迟导入，避免模块级副作用

        arm_ctrl = ControllerOptions(  # 构造机械臂控制器选项
            name=arm.arm_control,  # 控制器名称
            config=dict(arm.arm_control_config),  # 控制器参数拷贝
        )
        grip_ctrl = (  # 构造夹爪控制器选项（可能为空）
            None  # 无夹爪控制器时为 None
            if arm.gripper_control is None  # 夹爪控制器缺失
            else ControllerOptions(  # 否则构造选项
                name=arm.gripper_control,  # 夹爪控制器名称
                config=dict(arm.gripper_control_config),  # 夹爪控制器参数拷贝
            )
        )
        return ArmOptions(  # 返回 dexsuite 的单臂选项
            manipulator=arm.manipulator,  # 机械臂型号
            gripper=arm.gripper,  # 夹爪型号
            manipulator_controller=arm_ctrl,  # 机械臂控制器
            gripper_controller=grip_ctrl,  # 夹爪控制器
        )

    def to_make_kwargs(self) -> dict[str, Any]:  # 转为 dexsuite.make 的关键字参数
        """Convert this spec to keyword arguments for dexsuite.make."""
        from dexsuite.options import LayoutOptions, RobotOptions, SimOptions  # 延迟导入选项数据类

        sim = SimOptions(  # 构造仿真选项
            control_hz=int(self.control_hz),  # 控制频率
            performance_mode=bool(self.performance_mode),  # 性能模式
            n_envs=int(self.n_envs),  # 并行环境数
        )

        if self.type_of_robot == "single":  # 单臂模式
            if self.single is None:  # 必须提供单臂规格
                raise ValueError(  # 否则报错
                    "BuilderSpec.single must be set for type_of_robot='single'.",  # 错误信息
                )
            robot = RobotOptions(  # 构造机器人选项
                type_of_robot="single",  # 单臂类型
                single=self._to_arm_options(self.single),  # 转换单臂规格
            )
        elif self.type_of_robot == "bimanual":  # 双臂模式
            if self.left is None or self.right is None:  # 必须提供左右臂规格
                raise ValueError(  # 否则报错
                    "BuilderSpec.left/right must be set for type_of_robot='bimanual'.",  # 错误信息
                )
            layout = (  # 构造布局选项
                LayoutOptions(preset=self.layout_preset)  # 有预设则使用预设
                if self.layout_preset  # 预设非空
                else LayoutOptions()  # 否则使用默认布局
            )
            robot = RobotOptions(  # 构造机器人选项
                type_of_robot="bimanual",  # 双臂类型
                left=self._to_arm_options(self.left),  # 转换左臂规格
                right=self._to_arm_options(self.right),  # 转换右臂规格
                layout=layout,  # 布局选项
            )
        else:  # 未知机器人类型
            raise ValueError(f"Unknown type_of_robot: {self.type_of_robot!r}")  # 抛出错误

        kw: dict[str, Any] = {  # 组装关键字参数
            "sim": sim,  # 仿真选项
            "robot": robot,  # 机器人选项
            "render_mode": self.render_mode,  # 渲染模式
            "modalities": self.modalities,  # 观测模态
        }

        # Cameras: None uses defaults, [] disables, list selects explicitly.  # 相机约定说明：None 默认、[] 关闭、列表指定
        if self.cameras is None:  # None 表示使用默认相机
            return kw  # 不显式传 cameras
        if len(self.cameras) == 0:  # 空列表表示禁用相机
            kw["cameras"] = None  # 传 None 给底层 API 以禁用
            return kw  # 返回
        kw["cameras"] = list(self.cameras)  # 非空列表显式指定相机名
        return kw  # 返回最终参数
