"""Configuration options for robot hardware, controllers, and layout."""
# 中文释义：机器人硬件、控制器与布局的配置选项。

from __future__ import annotations  # 启用延迟注解求值

from dataclasses import dataclass, field  # 导入数据类装饰器与字段工厂
from functools import lru_cache  # 导入函数结果缓存装饰器
from typing import Any, Literal  # 导入 Any 与字面量类型

from dexsuite.utils.options_utils import load_config, resolve_workspace_strict  # 导入配置载入与工作空间解析函数

from .layout import LayoutOptions, PoseOptions  # 导入布局与位姿选项类
from .options import Vec3  # 导入三维向量类型别名


# --------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------- #
@lru_cache(maxsize=1)  # 缓存默认控制器信息，最多缓存 1 份
# 从 YAML 载入默认控制器名与全部控制器规格
def _load_controller_defaults() -> tuple[str, str, dict[str, dict[str, Any]]]:
    """Load default controller names and configurations from YAML files.

    Returns:
        A tuple containing the default manipulator controller name, the default
        gripper controller name, and a dictionary of all available controller
        specifications.

    Raises:
        TypeError: If a controllers.yaml section has the wrong type.
        ValueError: If the controllers.yaml file is missing required sections.
    """
    # 中文释义：返回默认机械臂控制器名、默认夹爪控制器名以及全部控制器规格字典。
    cfg = load_config("controllers")  # 读取 controllers 配置
    if not isinstance(cfg, dict):  # 若配置不是映射
        raise TypeError("controllers.yaml must be a mapping.")  # 报类型错误
    if "defaults" not in cfg or "controllers" not in cfg:  # 若缺少 defaults 或 controllers 段
        raise ValueError(  # 构造错误信息
            "controllers.yaml must contain 'defaults' and 'controllers' sections.",  # 错误信息：缺少必需段
        )  # 结束 raise
    dflt = cfg["defaults"]  # 取出 defaults 段
    ctrls = cfg["controllers"]  # 取出 controllers 段
    if "manipulator" not in dflt or "gripper" not in dflt:  # 若默认项缺少 manipulator 或 gripper
        raise ValueError(  # 构造错误信息
            "controllers.yaml.defaults must have 'manipulator' and 'gripper'.",  # 错误信息：默认项不完整
        )  # 结束 raise
    if not isinstance(ctrls, dict):  # 若控制器规格不是映射
        raise TypeError(  # 构造错误信息
            "controllers.yaml.controllers must be a mapping of controller_name "  # 错误信息第一行
            "-> params.",  # 错误信息第二行
        )  # 结束 raise
    return str(dflt["manipulator"]), str(dflt["gripper"]), ctrls  # 返回默认手臂名、默认夹爪名与规格字典


_DEFAULT_MANIPULATOR = "franka"  # 默认机械臂型号：franka
_DEFAULT_GRIPPER = "robotiq"  # 默认夹爪型号：robotiq
_DEFAULT_ROBOT_TYPE = "single"  # 默认机器人类型：单臂
_DEFAULT_VISUALIZE_TCP = False  # 默认不显示 TCP 标记
_DEFAULT_VISUALIZE_AABB = False  # 默认不显示工作空间包围盒


# 构造默认机械臂控制器选项
def _default_manipulator_controller() -> ControllerOptions:
    manip_ctrl, _grip_ctrl, specs = _load_controller_defaults()  # 载入默认控制器信息
    return ControllerOptions(  # 构造控制器选项
        name=manip_ctrl,  # 默认机械臂控制器名
        config=dict(specs.get(manip_ctrl, {})),  # 复制其参数配置
    )  # 构造结束


# 构造默认夹爪控制器选项
def _default_gripper_controller() -> ControllerOptions:
    _manip_ctrl, grip_ctrl, specs = _load_controller_defaults()  # 载入默认控制器信息（忽略机械臂默认名）
    return ControllerOptions(  # 构造控制器选项
        name=grip_ctrl,  # 默认夹爪控制器名
        config=dict(specs.get(grip_ctrl, {})),  # 复制其参数配置
    )  # 构造结束


@dataclass(slots=True)  # 使用 slots 的数据类
class AABBOptions:  # 轴对齐包围盒选项类（在机械臂基座坐标系中）
    """An axis-aligned bounding box (AABB) in the arm's base frame.

    Attributes:
        min: The (x, y, z) coordinates of the minimum corner of the box.
        max: The (x, y, z) coordinates of the maximum corner of the box.
    """
    # 中文释义：机械臂基座坐标系中的轴对齐包围盒，含最小角与最大角。

    min: Vec3 = (0.0, 0.0, 0.0)  # 包围盒最小角坐标（米，默认原点）
    max: Vec3 = (1.0, 1.0, 1.0)  # 包围盒最大角坐标（米，默认 1）

    def __post_init__(self) -> None:  # 构造后校验包围盒维度、数值类型与顺序
        """Validate that the bounding box is numeric and ordered."""
        # 中文释义：校验包围盒坐标均为数值且每个维度 min <= max。
        if len(self.min) != 3 or len(self.max) != 3:  # 若最小/最大角不是三维
            raise ValueError("AABB must have 3D min and max.")  # 报维度错误
        for v in (*self.min, *self.max):  # 逐个检查坐标值
            if not isinstance(v, (int, float)):  # 若坐标不是数值
                raise TypeError("AABB coordinates must be numeric.")  # 报类型错误
        if any(lo > hi for lo, hi in zip(self.min, self.max, strict=False)):  # 若任一维 min > max
            raise ValueError("AABBOptions: each min[i] must be <= max[i].")  # 报顺序错误


@dataclass(slots=True)  # 使用 slots 的数据类
class ControllerOptions:  # 控制器规格选项类
    """Specifications for a controller and its configuration.

    Attributes:
        name: The name of the controller, which must be registered in the
            controller registry.
        config: A dictionary of parameters to be passed to the controller's
            __init__ method during instantiation.
    """
    # 中文释义：描述一个控制器及其配置；name 须在控制器注册表中登记，config 传给控制器构造函数。

    name: str  # 控制器名称
    config: dict[str, Any] = field(default_factory=dict)  # 控制器参数配置（默认空字典）


@dataclass(slots=True)  # 使用 slots 的数据类
class ArmOptions:  # 单条机械臂选项类：机械臂、夹爪及其控制器
    """Specifications for a single robotic arm, including its gripper and controllers.

    This class specifies the hardware models for a manipulator and an optional
    gripper, as well as the controllers used to operate them. For modular
    arms, a gripper model must be specified. For integrated arms, the gripper
    field should be None or "builtin".

    Attributes:
        manipulator: The registered name of the manipulator model.
        gripper: The registered name of the gripper model, if applicable.
        manipulator_controller: The controller configuration for the arm.
        gripper_controller: The controller configuration for the gripper.
        workspace: An optional AABB defining the robot's operational workspace.
    """
    # 中文释义：描述单个机械臂的硬件型号与控制器配置；模块化机械臂须指定夹爪，集成式机械臂的 gripper 为 None 或 builtin。

    manipulator: str = _DEFAULT_MANIPULATOR  # 机械臂注册名（默认 franka）
    gripper: str | None = _DEFAULT_GRIPPER  # 夹爪注册名（默认 robotiq）

    manipulator_controller: ControllerOptions = field(  # 机械臂控制器选项
        default_factory=_default_manipulator_controller,  # 默认机械臂控制器工厂
    )  # 字段结束
    gripper_controller: ControllerOptions | None = field(  # 夹爪控制器选项（可为 None）
        default_factory=_default_gripper_controller,  # 默认夹爪控制器工厂
    )  # 字段结束

    workspace: AABBOptions | None = None  # 可选的工作空间包围盒

    def __post_init__(self) -> None:  # 构造后为已知机械臂解析默认工作空间
        """Resolve a default workspace for known manipulators."""
        # 中文释义：为已知机械臂解析默认工作空间。
        if self.workspace is None:  # 若未显式指定工作空间
            try:  # 尝试解析该型号的工作空间
                spec = resolve_workspace_strict(self.manipulator)  # 查询严格工作空间规格
            except ValueError:  # 若型号未知导致解析失败
                # Allow constructing options for unknown manipulators so errors can
                # be raised at build time (registry lookup) rather than at options
                # construction time.
                return  # 型号未知时放弃设置工作空间，留待构建阶段报错
            self.workspace = AABBOptions(min=tuple(spec["min"]), max=tuple(spec["max"]))  # 用规格构造包围盒选项


@dataclass(slots=True)  # 使用 slots 的数据类
class RobotOptions:  # 环境完整机器人配置类
    """The complete robot configuration for an environment.

    This class supports both single-arm and bimanual setups. For bimanual
    robots, left and right arm options must be provided, along with a layout
    preset. For single-arm robots, only the single arm option is used.

    Attributes:
        type_of_robot: The robot configuration type, either 'single' or
            'bimanual'.
        single: The configuration for a single-arm robot.
        left: The configuration for the left arm of a bimanual robot.
        right: The configuration for the right arm of a bimanual robot.
        layout: The placement options for the robot(s) in the world.
        visualize_tcp: If True, renders a visual marker for the Tool Center
            Point (TCP).
        visualize_aabb: If True, renders a visual marker for the workspace
            bounding box (AABB).
    """
    # 中文释义：环境的完整机器人配置，支持单臂与双臂；双臂需左右臂选项和布局预设，单臂只用 single。

    type_of_robot: Literal["single", "bimanual"] = _DEFAULT_ROBOT_TYPE  # 机器人类型：single 或 bimanual
    single: ArmOptions | None = None  # 单臂配置
    left: ArmOptions | None = None  # 双臂左臂配置
    right: ArmOptions | None = None  # 双臂右臂配置

    layout: LayoutOptions = field(default_factory=LayoutOptions)  # 机器人在世界中的摆放布局

    visualize_tcp: bool = _DEFAULT_VISUALIZE_TCP  # 是否绘制 TCP 标记
    visualize_aabb: bool = _DEFAULT_VISUALIZE_AABB  # 是否绘制工作空间包围盒标记

    def __post_init__(self) -> None:  # 构造后按单臂/双臂进行归一化与校验
        """Normalize and validate single-arm or bimanual robot options."""
        # 中文释义：归一化并校验单臂或双臂机器人选项。
        if self.type_of_robot == "single":  # 单臂类型
            self._post_init_single()  # 执行单臂后处理
            return  # 返回

        if self.type_of_robot == "bimanual":  # 双臂类型
            self._post_init_bimanual()  # 执行双臂后处理
            return  # 返回

        raise ValueError(f"Unknown type_of_robot '{self.type_of_robot}'.")  # 报未知机器人类型错误

    def _post_init_single(self) -> None:  # 单臂后处理：补默认值并禁止布局预设
        if self.single is None:  # 若未给单臂配置
            self.single = ArmOptions()  # 补默认机械臂选项
        if self.layout.single is None:  # 若未给单臂位姿
            self.layout.single = PoseOptions()  # 补默认位姿（原点无旋转）
        if self.layout.preset is not None:  # 若同时给了布局预设名
            raise ValueError(  # 构造错误信息
                "Single-arm robots do not use layout presets "  # 错误信息第一行：单臂不使用布局预设
                "(set 'single' pose explicitly if needed).",  # 错误信息第二行
            )  # 结束 raise

    def _post_init_bimanual(self) -> None:  # 双臂后处理：补默认值并解析布局预设
        if self.left is None:  # 若未给左臂配置
            self.left = ArmOptions()  # 补默认左臂选项
        if self.right is None:  # 若未给右臂配置
            self.right = ArmOptions()  # 补默认右臂选项

        user_left = self.layout.left is not None  # 用户是否显式给出左臂位姿
        user_right = self.layout.right is not None  # 用户是否显式给出右臂位姿
        if user_left and user_right:  # 若左右位姿都已给出
            return  # 无需再解析，直接返回

        if not self.layout.preset:  # 若未指定布局预设
            self.layout.preset = "side_by_side"  # 默认使用并排布局

        left_preset, right_preset = self.layout.resolve_bimanual(  # 从预设解析左右臂位姿
            self.left.manipulator,  # 左臂型号
            self.right.manipulator,  # 右臂型号
        )  # 解析结束

        if not user_left:  # 若用户未给左臂位姿
            self.layout.left = left_preset  # 使用解析结果
        if not user_right:  # 若用户未给右臂位姿
            self.layout.right = right_preset  # 使用解析结果
