"""Materialize validated public `ds.make` options."""
# 中文释义：将经校验的公开 ds.make 选项物化为具体配置对象。

from __future__ import annotations  # 启用延迟注解求值

from typing import Any  # 导入 Any 类型标注

from .camera import CamerasOptions  # 导入相机总选项类
from .camera_builder import build_camera_options  # 导入相机选项构建函数
from .direct import build_robot_options, build_sim_options, load_controller_specs  # 导入机器人/仿真选项构建与控制器规格加载函数
from .layout import LayoutOptions  # 导入布局选项类
from .robot import ArmOptions, ControllerOptions, RobotOptions  # 导入机械臂/控制器/机器人选项类
from .sim import SimOptions  # 导入仿真选项类
from .validation import normalize_make_options  # 导入关键字参数校验函数

__all__ = ["_build_robot_options", "build_make_options", "normalize_make_options"]  # 定义本模块对外公开的符号列表


# 根据 ds.make 关键字参数构建机器人、相机与仿真选项
def build_make_options(
    kw_in: dict[str, Any],  # 入参：参数字典
) -> tuple[RobotOptions, CamerasOptions, SimOptions, str | None]:  # 返回：(机器人选项, 相机选项, 仿真选项, 渲染模式)
    """Return resolved options for environment construction."""
    # 中文释义：返回用于构建环境的已解析选项。
    kw = dict(kw_in)  # 复制一份参数，避免修改调用方字典
    robot_in = kw.get("robot")  # 取出机器人选项
    cameras_in = kw.get("cameras")  # 取出相机选项
    layout_in = kw.get("layout")  # 取出布局选项
    sim_in = kw.get("sim")  # 取出仿真选项

    robot = build_robot_options(kw, robot_in)  # 构建机器人选项
    if isinstance(layout_in, LayoutOptions):  # 若布局以 LayoutOptions 对象传入
        robot.layout = layout_in  # 直接覆盖机器人布局
        robot.__post_init__()  # 重新执行校验
    elif isinstance(layout_in, str):  # 若布局以预设名字符串传入
        if robot.type_of_robot == "single":  # 单臂机器人不允许使用布局预设
            # 单臂请改用 LayoutOptions(single=...) 显式指定位姿
            raise ValueError(
                # 错误信息第一行（字符串字面量，不修改）
                "Single-arm robots do not use layout presets. "
                # 错误信息第二行
                "Use layout=LayoutOptions(single=PoseOptions(...)) or set "
                # 错误信息第三行
                "robot.layout.single.",
            )  # 结束 raise
        robot.layout = LayoutOptions(preset=layout_in)  # 用预设名构造布局选项
        robot.__post_init__()  # 重新执行校验

    sim = build_sim_options(kw, sim_in)  # 构建仿真选项
    control_dt = 1.0 / float(sim.control_hz)  # 由控制频率计算控制周期（秒）
    robot = _materialize_robot_controllers(robot, control_dt=control_dt)  # 用控制周期物化各控制器配置

    cameras = build_camera_options(  # 构建相机选项
        kw,  # 传入参数字典
        cameras_in if isinstance(cameras_in, CamerasOptions) else None,  # 仅当相机选项对象时传入，否则传 None
    )  # 结束调用
    return robot, cameras, sim, kw.get("render_mode")  # 返回四元组


_ADAPTIVE_CONTROLLER_DT_KEYS: dict[str, str] = {  # 控制器到其 dt 参数名的映射
    "osc_pose": "mink_dt",  # OSC 位姿控制器的 dt 键为 mink_dt
    "osc_pose_abs": "mink_dt",  # OSC 绝对位姿
    "osc_pose_abs_quat": "mink_dt",  # OSC 绝对位姿（四元数）
    "ik_pose": "ik_dt",  # IK 位姿控制器的 dt 键为 ik_dt
}  # 映射结束


# 将单个控制器配置与 YAML 默认值合并
def _materialize_controller_config(
    ctrl: ControllerOptions,  # 控制器选项
    *,  # 仅关键字分隔符
    control_dt: float,  # 控制周期（秒）
) -> ControllerOptions:  # 返回新的控制器选项
    specs = load_controller_specs()  # 读取控制器规格配置
    yaml_defaults = dict(specs.get(ctrl.name, {}))  # 取该控制器名的 YAML 默认参数
    user_cfg = dict(ctrl.config or {})  # 用户的显式配置
    merged = {**yaml_defaults, **user_cfg}  # 合并，用户配置优先
    dt_key = _ADAPTIVE_CONTROLLER_DT_KEYS.get(ctrl.name)  # 查询该控制器对应的 dt 参数名
    if dt_key is not None and dt_key not in user_cfg:  # 若存在 dt 键且用户未显式给出
        merged[dt_key] = float(control_dt)  # 自动填入控制周期
    return ControllerOptions(name=ctrl.name, config=merged)  # 返回合并后的控制器选项


# 物化单条机械臂上的手臂与夹爪控制器
def _materialize_arm_controllers(arm: ArmOptions, *, control_dt: float) -> None:
    if isinstance(arm.manipulator_controller, ControllerOptions):  # 若手臂控制器是 ControllerOptions
        arm.manipulator_controller = _materialize_controller_config(  # 合并其配置
            arm.manipulator_controller,  # 传入手臂控制器
            control_dt=control_dt,  # 传入控制周期
        )  # 结束调用
    if isinstance(arm.gripper_controller, ControllerOptions):  # 若夹爪控制器是 ControllerOptions
        arm.gripper_controller = _materialize_controller_config(  # 合并其配置
            arm.gripper_controller,  # 传入夹爪控制器
            control_dt=control_dt,  # 传入控制周期
        )  # 结束调用


# 物化整个机器人的全部控制器
def _materialize_robot_controllers(
    robot_options: RobotOptions,  # 机器人选项
    *,  # 仅关键字分隔符
    control_dt: float,  # 控制周期（秒）
) -> RobotOptions:  # 返回机器人选项
    if robot_options.type_of_robot == "single" and isinstance(  # 单臂机器人且已给出 ArmOptions
        robot_options.single,  # 单臂选项
        ArmOptions,  # 类型检查
    ):  # 条件结束
        _materialize_arm_controllers(robot_options.single, control_dt=control_dt)  # 物化单臂控制器
        return robot_options  # 返回机器人选项

    if robot_options.type_of_robot == "bimanual":  # 双臂机器人
        if isinstance(robot_options.left, ArmOptions):  # 若左臂为 ArmOptions
            _materialize_arm_controllers(robot_options.left, control_dt=control_dt)  # 物化左臂控制器
        if isinstance(robot_options.right, ArmOptions):  # 若右臂为 ArmOptions
            _materialize_arm_controllers(robot_options.right, control_dt=control_dt)  # 物化右臂控制器
    return robot_options  # 返回机器人选项


_build_robot_options = build_robot_options  # 导出别名，指向 build_robot_options
