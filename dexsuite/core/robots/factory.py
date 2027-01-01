# 模块说明：从配置选项创建机器人实例。
"""Create robot instances from configuration options."""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import torch  # 导入 PyTorch 张量库（用于偏航角到四元数转换）

from dexsuite.core.components.arm import (  # 导入机械臂模型基类
    IntegratedManipulatorModel,  # 一体化机械臂模型基类
    ModularManipulatorModel,  # 模块化机械臂模型基类
)
from dexsuite.core.registry import GRIP_REG, MANIP_REG  # 导入夹爪与机械臂注册表
from dexsuite.core.robots.integrated_robot import IntegratedRobot  # 导入一体化机器人封装
from dexsuite.core.robots.modular_robot import ModularRobot  # 导入模块化机器人封装
from dexsuite.options import ArmOptions, ControllerOptions, PoseOptions, RobotOptions  # 导入各选项类
from dexsuite.utils import rpy_to_quat  # 导入滚转-俯仰-偏航转四元数工具

__all__ = ["make_arm_from_options", "make_robot_from_options"]  # 本模块对外公开的符号


def _ensure_normalized(opt: ControllerOptions | None) -> ControllerOptions | None:  # 确保控制器动作默认归一化
    # 说明：除非用户显式设置，否则将控制器配置的 normalized 置为 True；
    # 从而在定义动作空间时无需硬件限位（尤其对于力矩控制）。
    # 返回：修改后的控制器选项，输入为 None 时返回 None。
    """Ensure that controller actions are normalized by default.

    This helper function sets normalized=True in the controller configuration
    unless it has been explicitly set by the user. This avoids the need for
    hardware limits when defining the action space, especially for torque control.

    Args:
        opt: The controller options to modify.

    Returns:
        The modified controller options, or None if the input was None.
    """
    if opt is None:  # 若控制器选项为空
        return None  # 返回 None
    config = dict(opt.config or {})  # 复制控制器配置字典（缺省为空）
    config.setdefault("normalized", True)  # 若未显式设置 normalized 则默认置 True
    return ControllerOptions(name=opt.name, config=config)  # 返回带新配置的控制器选项


def make_robot_from_options(*, robot_options: RobotOptions, scene):  # 从高层选项创建单臂或双臂机器人
    # 说明：工厂函数读取 robot_options 并实例化对应机器人类（IntegratedRobot、ModularRobot 或 BimanualRobot）。
    # 返回：对应选项的机器人实例。
    # 抛出：ValueError 当缺少必需选项（如机械臂）；TypeError 当 type_of_robot 未知。
    """Create a single-arm or bimanual robot from high-level options.

    This factory function reads the robot_options and instantiates the
    appropriate robot class (IntegratedRobot, ModularRobot, or BimanualRobot)
    with the specified configurations.

    Args:
        robot_options: The main robot configuration object.
        scene: The simulation scene to add the robot to.

    Returns:
        An instance of a robot class corresponding to the provided options.

    Raises:
        ValueError: If a required option (e.g., manipulator) is not specified.
        TypeError: If an unknown type_of_robot is provided.
    """
    if robot_options.type_of_robot == "single":  # 若为单臂机器人
        pose_options = robot_options.layout.single  # 取单臂基座位姿选项
        arm_options = robot_options.single  # 取单臂机械臂选项
        if arm_options.manipulator is None:  # 若未指定机械臂
            raise ValueError("A manipulator has to be defined")  # 报数值错误

        return make_arm_from_options(  # 调用单臂工厂构建机器人并返回
            arm_options=arm_options,  # 机械臂选项
            scene=scene,  # 场景
            pose_options=pose_options,  # 基座位姿选项
            visualize_tcp=robot_options.visualize_tcp,  # TCP 可视化开关
        )

    if robot_options.type_of_robot == "bimanual":  # 若为双臂机器人
        pose_left = robot_options.layout.left  # 取左臂基座位姿选项
        pose_right = robot_options.layout.right  # 取右臂基座位姿选项
        arm_options_left = robot_options.left  # 取左臂机械臂选项
        arm_options_right = robot_options.right  # 取右臂机械臂选项

        from dexsuite.core.robots.bimanual_robot import BimanualRobot  # 延迟导入双臂机器人封装

        return BimanualRobot(  # 构造并返回双臂机器人
            arm_options=(arm_options_left, arm_options_right),  # 左右臂选项对
            scene=scene,  # 场景
            pose_options=(pose_left, pose_right),  # 左右基座位姿选项对
            visualize_tcp=robot_options.visualize_tcp,  # TCP 可视化开关
        )

    raise TypeError(  # 类型不符则报类型错误
        "type_of_robot should be 'single' or 'bimanual'. "  # 错误信息前半
        f"(Got {robot_options.type_of_robot})",  # 错误信息后半（实际值）
    )


def make_arm_from_options(  # 从选项创建单臂机器人（模块化或一体化）
    *,  # 后续参数须以关键字传递
    arm_options: ArmOptions,  # 机械臂配置选项
    scene,  # 添加机器人的仿真场景
    pose_options: PoseOptions,  # 机器人基座摆放选项
    visualize_tcp: bool = True,  # 是否可视化工具中心点（默认开）
):
    # 说明：从注册表实例化机械臂模型，并依据机械臂类型决定创建 ModularRobot 或 IntegratedRobot。
    # 返回：ModularRobot 或 IntegratedRobot 实例。
    # 抛出：ValueError 当指定机械臂或夹爪在注册表中找不到，或控制器配置无效；TypeError 当机械臂模型为未知子类。
    """Create a single-arm robot (modular or integrated) from options.

    This function instantiates a manipulator model from the registry and
    determines whether to create a ModularRobot or an IntegratedRobot
    based on the manipulator's type.

    Args:
        arm_options: The configuration options for the arm.
        scene: The simulation scene to add the robot to.
        pose_options: The placement options for the robot's base.
        visualize_tcp: If True, enables visualization of the Tool Center Point.

    Returns:
        An instance of ModularRobot or IntegratedRobot.

    Raises:
        ValueError: If a specified manipulator or gripper is not found in the
            registries, or if the controller configuration is invalid.
        TypeError: If the manipulator model is of an unknown subclass.
    """
    manip_cls = MANIP_REG.get(arm_options.manipulator)  # 按名查找机械臂模型类
    if manip_cls is None:  # 若未找到
        raise ValueError(f"Unknown manipulator ({arm_options.manipulator})")  # 报未知机械臂错误
    manipulator = manip_cls()  # 实例化机械臂模型

    base_pos = pose_options.pos  # 取基座位置
    if pose_options.quat is not None:  # 若给出了四元数
        quat = pose_options.quat  # 直接使用四元数
    elif pose_options.yaw_rad is not None:  # 否则若给出了偏航角
        quat = rpy_to_quat(torch.tensor([0.0, 0.0, float(pose_options.yaw_rad)])).cpu()  # 由偏航角转四元数（滚转/俯仰为 0）
    else:  # 两者都未给出
        raise ValueError("rotation is not defined")  # 报未定义旋转错误

    if isinstance(manipulator, IntegratedManipulatorModel):  # 若为一体式机械臂模型
        return IntegratedRobot(  # 构造并返回一体化机器人
            manipulator=manipulator,  # 机械臂模型
            arm_control_options=_ensure_normalized(arm_options.manipulator_controller),  # 归一化臂控制器
            gripper_control_options=_ensure_normalized(arm_options.gripper_controller),  # 归一化夹爪控制器
            scene=scene,  # 场景
            base_pos=base_pos,  # 基座位置
            quat=quat,  # 基座姿态
            visualize_tcp=visualize_tcp,  # TCP 可视化
        )

    if isinstance(manipulator, ModularManipulatorModel):  # 若为模块化机械臂模型
        grip_name = arm_options.gripper  # 取夹爪名
        if grip_name is None:  # 若未指定夹爪
            available_adapters = ", ".join(sorted(manipulator.adapters)) or "<none>"  # 列出可用适配器
            raise ValueError(  # 报缺少夹爪错误
                f"Modular manipulator '{type(manipulator).__name__}' requires a gripper. "  # 错误信息前半
                f"Available adapters: {available_adapters}.",  # 可用适配器列表
            )

        grip_cls = GRIP_REG.get(grip_name)  # 按名查找夹爪模型类
        if grip_cls is None:  # 若未找到
            available_grippers = ", ".join(sorted(GRIP_REG)) or "<none>"  # 列出可用夹爪
            raise ValueError(  # 报未知夹爪错误
                f"Modular manipulator '{type(manipulator).__name__}' requires a known gripper model "  # 错误信息前半
                f"(got {grip_name}). Available grippers: {available_grippers}.",  # 错误信息后半
            )
        gripper = grip_cls()  # 实例化夹爪模型
        gripper._registry_name = grip_name  # 记录夹爪注册名

        _validate_gripper_controller(arm_options.gripper_controller)  # 校验夹爪控制器名称合法性

        return ModularRobot(  # 构造并返回模块化机器人
            manipulator=manipulator,  # 机械臂模型
            gripper=gripper,  # 夹爪模型
            arm_control_options=_ensure_normalized(arm_options.manipulator_controller),  # 归一化臂控制器
            gripper_control_options=_ensure_normalized(arm_options.gripper_controller),  # 归一化夹爪控制器
            scene=scene,  # 场景
            base_pos=base_pos,  # 基座位置
            quat=quat,  # 基座姿态
            visualize_tcp=visualize_tcp,  # TCP 可视化
        )

    raise TypeError(f"Unknown manipulator subclass ({type(manipulator).__name__})")  # 未知机械臂子类报类型错误


def _validate_gripper_controller(  # 校验夹爪控制器名称是否合法
    gripper_controller: ControllerOptions | None,  # 夹爪控制器选项
) -> None:  # 返回类型为空
    if gripper_controller is not None and gripper_controller.name not in {  # 若控制器存在但名称不在允许集合中
        "joint_position",  # 允许：关节位置
        "joint_velocity",  # 允许：关节速度
        "joint_torque",  # 允许：关节力矩
    }:
        raise ValueError(  # 报非法控制器错误
            f"Invalid gripper controller '{gripper_controller.name}'. Grippers only support "  # 错误信息前半
            "joint_position | joint_velocity | joint_torque.",  # 错误信息后半
        )
