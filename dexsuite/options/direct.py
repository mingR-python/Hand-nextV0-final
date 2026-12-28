"""Build robot and simulation options from direct `ds.make` arguments."""
# 中文释义：根据直接传入的 ds.make 参数构建机器人与仿真选项。

from __future__ import annotations  # 启用延迟注解求值

from typing import Any  # 导入 Any 类型标注

from dexsuite.utils.options_utils import load_config  # 导入读取配置文件的工具函数

from .layout import LayoutOptions  # 导入布局选项类
from .robot import ArmOptions, ControllerOptions, RobotOptions  # 导入机械臂/控制器/机器人选项类
from .sim import SimOptions  # 导入仿真选项类


# 根据对象或直接参数解析出机器人选项
def build_robot_options(
    kw: dict[str, Any],  # 入参：归一化后的 ds.make 关键字字典
    existing: RobotOptions | None,  # 入参：显式机器人选项或 None
) -> RobotOptions:  # 返回：用于构建环境的机器人选项
    """Return robot options resolved from object or direct arguments.

    Args:
        kw: Normalized `ds.make` keyword arguments.
        existing: Explicit robot options object, or `None`.

    Returns:
        Robot options used to construct the environment.

    Raises:
        ValueError: When required direct robot arguments are missing or malformed.
    """
    # 中文释义：返回由对象或直接参数解析得到的机器人选项。
    if isinstance(existing, RobotOptions):  # 若已提供机器人选项对象
        return existing  # 直接返回

    manipulator = kw.get("manipulator")  # 读取 manipulator 参数
    if manipulator is None:  # 若缺少 manipulator
        raise ValueError("Missing required 'manipulator' argument.")  # 报缺少必需参数错误

    manipulator_tuple = _as_tuple(manipulator)  # 归一化为元组
    if len(manipulator_tuple) == 1:  # 单个机械臂
        return _build_single_robot_options(kw, manipulator_tuple[0])  # 构建单臂机器人选项
    if len(manipulator_tuple) == 2:  # 两个机械臂
        return _build_bimanual_robot_options(kw, manipulator_tuple)  # 构建双臂机器人选项

    raise ValueError(  # 构造错误信息
        "manipulator must be a string (single) or a length-2 pair (bimanual).",  # 错误信息：manipulator 须为字符串或二元组
    )  # 结束 raise


# 根据对象或直接参数解析出仿真选项
def build_sim_options(kw: dict[str, Any], existing: SimOptions | None) -> SimOptions:
    """Return simulation options resolved from object or direct arguments.

    Args:
        kw: Normalized `ds.make` keyword arguments.
        existing: Explicit simulation options object, or `None`.

    Returns:
        Simulation options used to construct the environment.
    """
    # 中文释义：返回由对象或直接参数解析得到的仿真选项。
    if isinstance(existing, SimOptions):  # 若已提供仿真选项对象
        return existing  # 直接返回

    defaults = SimOptions()  # 构造默认仿真选项以取默认值
    return SimOptions(  # 用直接参数构造仿真选项
        control_hz=int(kw.get("control_hz", defaults.control_hz)),  # 控制频率（缺省用默认值）
        performance_mode=bool(kw.get("performance_mode", defaults.performance_mode)),  # 性能模式（缺省用默认值）
        n_envs=int(kw.get("n_envs", defaults.n_envs)),  # 并行环境数（缺省用默认值）
    )  # 构造结束


# 从包内配置载入控制器规格
def load_controller_specs() -> dict[str, dict[str, Any]]:
    """Return controller specifications from the package configuration.

    Returns:
        Mapping from controller name to default controller config.

    Raises:
        TypeError: When the controller config file is not a mapping.
    """
    # 中文释义：返回控制器名到默认配置的映射。
    cfg = load_config("controllers")  # 读取 controllers 配置
    if not isinstance(cfg, dict):  # 若配置不是映射
        raise TypeError("controllers.yaml must be a mapping.")  # 报类型错误
    controllers = cfg.get("controllers")  # 取出 controllers 段
    if not isinstance(controllers, dict):  # 若该段不是映射
        raise TypeError("controllers.yaml must contain a 'controllers' mapping.")  # 报缺少 controllers 映射错误
    return controllers  # 返回控制器规格映射


# 按控制器名载入默认配置并构造控制器选项
def controller_options_from_name(name: str | None) -> ControllerOptions | None:
    """Return controller options loaded from config defaults.

    Args:
        name: Controller name, or `None`.

    Returns:
        Controller options for the requested controller, or `None`.
    """
    # 中文释义：返回指定控制器的选项对象；名称为 None 时返回 None。
    if name is None:  # 未指定控制器名
        return None  # 返回 None
    specs = load_controller_specs()  # 载入控制器规格
    params = dict(specs.get(name, {}))  # 复制该控制器的参数（无则空字典）
    return ControllerOptions(name=name, config=params)  # 构造并返回控制器选项


# 把标量或序列统一转为元组
def _as_tuple(value: Any) -> tuple[Any, ...]:
    if value is None:  # None 视为空元组
        return ()  # 返回空元组
    if isinstance(value, (tuple, list)):  # 若已是元组/列表
        return tuple(value)  # 转为元组
    return (value,)  # 单个值包装为单元素元组


# 构建单臂机器人的选项
def _build_single_robot_options(kw: dict[str, Any], manipulator: Any) -> RobotOptions:
    gripper = kw.get("gripper")  # 读取夹爪参数
    if isinstance(gripper, (tuple, list)):  # 若夹爪以序列给出
        gripper = gripper[0]  # 取第一个

    defaults = ArmOptions()  # 构造默认机械臂选项以取控制器默认值
    single = ArmOptions(  # 构造单臂选项
        manipulator=str(manipulator),  # 机械臂型号名（转字符串）
        gripper=gripper,  # 夹爪型号名
        manipulator_controller=controller_options_from_name(kw.get("arm_control"))  # 按 arm_control 载入手臂控制器
        or defaults.manipulator_controller,  # 未指定时用默认手臂控制器
        gripper_controller=controller_options_from_name(kw.get("gripper_control"))  # 按 gripper_control 载入夹爪控制器
        or defaults.gripper_controller,  # 未指定时用默认夹爪控制器
    )  # 构造结束
    return RobotOptions(type_of_robot="single", single=single)  # 返回单臂机器人选项


# 构建双臂机器人的选项
def _build_bimanual_robot_options(
    kw: dict[str, Any],  # 入参：参数字典
    manipulator_pair: tuple[Any, ...],  # 入参：左右机械臂型号二元组
) -> RobotOptions:  # 返回：双臂机器人选项
    gripper_pair = _resolve_bimanual_gripper_pair(kw.get("gripper"))  # 解析左右夹爪型号
    defaults = ArmOptions()  # 构造默认机械臂选项以取控制器默认值
    arm_controller = (  # 解析左右共用的手臂控制器
        controller_options_from_name(kw.get("arm_control"))  # 按 arm_control 载入
        or defaults.manipulator_controller  # 未指定时用默认值
    )  # 表达式结束
    gripper_controller = (  # 解析左右共用的夹爪控制器
        controller_options_from_name(kw.get("gripper_control"))  # 按 gripper_control 载入
        or defaults.gripper_controller  # 未指定时用默认值
    )  # 表达式结束

    left = ArmOptions(  # 构造左臂选项
        manipulator=str(manipulator_pair[0]),  # 左机械臂型号
        gripper=gripper_pair[0],  # 左夹爪型号
        manipulator_controller=arm_controller,  # 手臂控制器
        gripper_controller=gripper_controller,  # 夹爪控制器
    )  # 构造结束
    right = ArmOptions(  # 构造右臂选项
        manipulator=str(manipulator_pair[1]),  # 右机械臂型号
        gripper=gripper_pair[1],  # 右夹爪型号
        manipulator_controller=arm_controller,  # 手臂控制器
        gripper_controller=gripper_controller,  # 夹爪控制器
    )  # 构造结束
    layout_preset = kw.get("layout")  # 读取布局参数
    layout = (  # 根据布局参数构造布局选项
        LayoutOptions(preset=layout_preset)  # 字符串则作为双臂布局预设名
        if isinstance(layout_preset, str)  # 条件判断
        else LayoutOptions()  # 否则使用默认布局
    )  # 表达式结束
    return RobotOptions(type_of_robot="bimanual", left=left, right=right, layout=layout)  # 返回双臂机器人选项


# 解析双臂夹爪型号：字符串时左右复用，序列时须为二元组
def _resolve_bimanual_gripper_pair(gripper: Any) -> tuple[Any, Any]:
    if isinstance(gripper, (tuple, list)):  # 若以序列给出
        if len(gripper) != 2:  # 若长度不是 2
            raise ValueError(  # 构造错误信息
                "For bimanual, 'gripper' must be a string (replicated) "  # 错误信息第一行
                "or a length-2 pair.",  # 错误信息第二行
            )  # 结束 raise
        return str(gripper[0]), str(gripper[1])  # 返回左右夹爪型号字符串
    return gripper, gripper  # 字符串则左右复用


__all__ = [  # 定义本模块对外公开的符号列表
    "build_robot_options",  # 机器人选项构建函数
    "build_sim_options",  # 仿真选项构建函数
    "controller_options_from_name",  # 按名称构造控制器选项
    "load_controller_specs",  # 载入控制器规格
]  # 列表结束
