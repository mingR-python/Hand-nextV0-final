"""Default builder spec generation.

This module centralizes how the interactive builder chooses its initial state.
"""

from __future__ import annotations  # 启用延迟求值的注解，允许在类型提示中使用前向引用

if __package__:  # 若以包形式被导入（存在包名）
    from scripts.interactive_builder.spec import ArmSpec, BuilderSpec  # 从包内路径导入单臂规格与构建器规格数据类
else:  # 否则作为独立脚本直接运行时
    from spec import ArmSpec, BuilderSpec  # 从同目录模块导入单臂规格与构建器规格数据类


def default_spec() -> BuilderSpec:  # 生成默认的构建器规格
    """Return a reasonable default BuilderSpec.

    Preference order:
    1) Use the dexsuite.options dataclasses (ensures consistency with YAML).
    2) Fall back to common hard-coded defaults if options cannot be imported.
    """
    try:  # 首先尝试使用 dexsuite 的 options 数据类以保持与 YAML 一致
        from dexsuite.options import RobotOptions, SimOptions  # 机器人配置与仿真配置数据类
    except ImportError:  # 若 dexsuite.options 不可导入则回退到硬编码默认值
        return BuilderSpec(  # 构造回退用的默认规格
            task="reach",  # 默认任务为 reach（到达）
            type_of_robot="single",  # 默认单臂模式
            single=ArmSpec(  # 单臂配置
                manipulator="franka",  # 机械臂为 Franka
                gripper="robotiq",  # 夹爪为 Robotiq
                arm_control="osc_pose",  # 机械臂控制方式为 OSC 位姿控制
                gripper_control="joint_position",  # 夹爪控制方式为关节位置控制
            ),
            control_hz=20,  # 控制频率 20 Hz
            n_envs=1,  # 并行环境数量 1
            cameras=None,  # 不配置相机
            render_mode="human",  # 渲染模式为可视化窗口
            input_device="keyboard",  # 输入设备为键盘
        )

    ro = RobotOptions()  # 实例化默认机器人配置
    sim = SimOptions()  # 实例化默认仿真配置

    if ro.type_of_robot == "single":  # 若默认配置为单臂模式
        arm = ro.single  # 取出单臂配置
        if arm is None:  # 单臂模式下单臂配置不能为空
            raise ValueError("Default RobotOptions.single is required for single mode.")  # 否则抛出错误
        return BuilderSpec(  # 用单臂配置构造构建器规格
            task="reach",  # 默认任务为 reach
            type_of_robot="single",  # 单臂模式
            single=ArmSpec(  # 单臂规格
                manipulator=arm.manipulator,  # 机械臂型号取自配置
                gripper=arm.gripper,  # 夹爪型号取自配置
                arm_control=arm.manipulator_controller.name,  # 机械臂控制器名称
                gripper_control=(  # 夹爪控制方式（可能为空）
                    None  # 若无夹爪控制器则为 None
                    if arm.gripper_controller is None  # 夹爪控制器缺失时
                    else arm.gripper_controller.name  # 否则取夹爪控制器名称
                ),
                arm_control_config=dict(arm.manipulator_controller.config),  # 机械臂控制器配置的浅拷贝
                gripper_control_config=(  # 夹爪控制器配置（可能为空）
                    {}  # 无夹爪控制器时为空字典
                    if arm.gripper_controller is None  # 夹爪控制器缺失时
                    else dict(arm.gripper_controller.config)  # 否则复制其配置
                ),
            ),
            control_hz=sim.control_hz,  # 控制频率取自仿真配置
            n_envs=sim.n_envs,  # 并行环境数取自仿真配置
            performance_mode=sim.performance_mode,  # 性能模式取自仿真配置
            cameras=None,  # 不配置相机
            render_mode="human",  # 可视化渲染
            input_device="keyboard",  # 键盘输入
        )

    left = ro.left  # 取出双臂模式下的左臂配置
    right = ro.right  # 取出双臂模式下的右臂配置
    if left is None or right is None:  # 双臂模式要求左右臂配置都存在
        raise ValueError(  # 否则抛出错误
            "Default RobotOptions.left/right are required for bimanual mode.",  # 错误信息
        )
    return BuilderSpec(  # 用双臂配置构造构建器规格
        task="bimanual_reach",  # 默认双臂到达任务
        type_of_robot="bimanual",  # 双臂模式
        left=ArmSpec(  # 左臂规格
            manipulator=left.manipulator,  # 左臂机械臂型号
            gripper=left.gripper,  # 左臂夹爪型号
            arm_control=left.manipulator_controller.name,  # 左臂控制器名称
            gripper_control=(  # 左臂夹爪控制方式（可能为空）
                None  # 无夹爪控制器
                if left.gripper_controller is None  # 缺失时
                else left.gripper_controller.name  # 否则取名称
            ),
            arm_control_config=dict(left.manipulator_controller.config),  # 左臂控制器配置拷贝
            gripper_control_config=(  # 左臂夹爪控制器配置
                {}  # 无夹爪控制器时为空
                if left.gripper_controller is None  # 缺失时
                else dict(left.gripper_controller.config)  # 否则复制配置
            ),
        ),
        right=ArmSpec(  # 右臂规格
            manipulator=right.manipulator,  # 右臂机械臂型号
            gripper=right.gripper,  # 右臂夹爪型号
            arm_control=right.manipulator_controller.name,  # 右臂控制器名称
            gripper_control=(  # 右臂夹爪控制方式（可能为空）
                None  # 无夹爪控制器
                if right.gripper_controller is None  # 缺失时
                else right.gripper_controller.name  # 否则取名称
            ),
            arm_control_config=dict(right.manipulator_controller.config),  # 右臂控制器配置拷贝
            gripper_control_config=(  # 右臂夹爪控制器配置
                {}  # 无夹爪控制器时为空
                if right.gripper_controller is None  # 缺失时
                else dict(right.gripper_controller.config)  # 否则复制配置
            ),
        ),
        layout_preset=ro.layout.preset,  # 场景布局预设名称
        control_hz=sim.control_hz,  # 控制频率
        n_envs=sim.n_envs,  # 并行环境数
        performance_mode=sim.performance_mode,  # 性能模式
        cameras=None,  # 不配置相机
        render_mode="human",  # 可视化渲染
        input_device="none",  # 双臂默认不使用输入设备
    )
