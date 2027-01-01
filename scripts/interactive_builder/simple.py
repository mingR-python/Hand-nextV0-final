"""Non-curses fallback builder (plain stdin prompts).

This exists primarily for platforms where curses is unavailable.
"""

from __future__ import annotations  # 启用延迟求值的注解，允许前向引用类型提示

if __package__:  # 若以包形式导入
    from scripts.interactive_builder.defaults import default_spec  # 默认规格生成函数
    from scripts.interactive_builder.registry_scan import (  # 从注册表扫描模块导入以下查询函数
        available_controllers,  # 列出可用控制器
        available_grippers,  # 列出可用夹爪
        available_manipulators,  # 列出可用机械臂
        available_tasks,  # 列出可用任务
        manipulator_infos,  # 机械臂元信息
        supported_grippers_for_manipulator,  # 查询某机械臂兼容的夹爪
    )
    from scripts.interactive_builder.spec import (  # 从规格模块导入以下类型与工具
        POSE_BACKENDS,  # 位姿控制后端列表
        ArmSpec,  # 单臂规格数据类
        BuilderSpec,  # 构建器规格数据类
        arm_backend,  # 读取当前臂控制后端
        controller_supports_backend,  # 判断控制器是否支持切换后端
        set_arm_backend,  # 设置臂控制后端
    )
else:  # 否则作为独立脚本运行
    from defaults import default_spec  # 从同目录导入默认规格函数
    from registry_scan import (  # 从同目录导入注册表查询函数
        available_controllers,  # 列出可用控制器
        available_grippers,  # 列出可用夹爪
        available_manipulators,  # 列出可用机械臂
        available_tasks,  # 列出可用任务
        manipulator_infos,  # 机械臂元信息
        supported_grippers_for_manipulator,  # 查询兼容夹爪
    )
    from spec import (  # 从同目录规格模块导入类型与工具
        POSE_BACKENDS,  # 位姿控制后端列表
        ArmSpec,  # 单臂规格数据类
        BuilderSpec,  # 构建器规格数据类
        arm_backend,  # 读取当前控制后端
        controller_supports_backend,  # 判断是否支持切换后端
        set_arm_backend,  # 设置控制后端
    )


def _choose(prompt: str, options: list[str], *, default: str | None = None) -> str:  # 通用编号选择菜单
    if not options:  # 选项列表为空时无法选择
        raise ValueError(f"No options available for {prompt!r}")  # 抛出错误
    idx_default = options.index(default) if (default in options) else 0  # 计算默认选项索引，默认值为首项
    while True:  # 循环直到读到合法输入
        print(f"\n{prompt}")  # 打印提示标题
        for i, opt in enumerate(options, start=1):  # 从 1 开始编号遍历选项
            mark = "*" if (i - 1) == idx_default else " "  # 默认项前标记星号
            print(f"  {mark} {i:2d}) {opt}")  # 打印编号与选项文本
        raw = input(f"Select [1-{len(options)}] (default {idx_default + 1}): ").strip()  # 读取用户输入并去空白
        if raw == "":  # 空输入表示采用默认
            return options[idx_default]  # 返回默认选项
        try:  # 尝试把输入解析为整数
            k = int(raw)  # 转换为整数序号
        except ValueError:  # 非整数则重新询问
            continue  # 继续循环
        if 1 <= k <= len(options):  # 序号在有效范围内
            return options[k - 1]  # 返回对应选项


def _default_arm(manipulators: list[str], grippers: list[str]) -> ArmSpec:  # 构造默认单臂规格
    return ArmSpec(  # 返回单臂规格
        manipulator=manipulators[0] if manipulators else "franka",  # 首选第一个机械臂，否则用 franka
        gripper=grippers[0] if grippers else None,  # 首选第一个夹爪，否则为空
        arm_control="osc_pose",  # 默认机械臂控制器为 OSC 位姿
        gripper_control="joint_position",  # 默认夹爪控制器为关节位置
    )


def _edit_arm(  # 交互式编辑一条臂的配置
    label: str,  # 臂的标签（Single/Left/Right）
    arm: ArmSpec | None,  # 现有臂规格，可为空
    *,  # 以下为仅关键字参数
    manipulators: list[str],  # 可用机械臂列表
    grippers: list[str],  # 可用夹爪列表
    controllers: list[str],  # 可用控制器列表
    manip_kinds: dict[str, str],  # 机械臂种类映射（如 integrated）
) -> ArmSpec:  # 返回编辑后的臂规格
    if arm is None:  # 若初始没有臂规格
        arm = _default_arm(manipulators, grippers)  # 创建默认臂规格

    arm.manipulator = _choose(  # 选择机械臂型号
        f"{label} manipulator",  # 提示文字
        manipulators,  # 候选机械臂
        default=arm.manipulator,  # 默认当前值
    )
    if manip_kinds.get(arm.manipulator) == "integrated":  # 若机械臂自带集成夹爪
        arm.gripper = None  # 无需单独夹爪
    else:  # 否则需要选择夹爪
        supported = supported_grippers_for_manipulator(arm.manipulator)  # 查询该机械臂兼容的夹爪
        grip_opts = supported if supported else grippers  # 优先用兼容列表，否则用全部夹爪
        if grip_opts:  # 若存在可选夹爪
            arm.gripper = _choose(  # 选择夹爪型号
                f"{label} gripper",  # 提示文字
                grip_opts,  # 候选夹爪
                default=arm.gripper,  # 默认当前值
            )

    prev_arm_control = arm.arm_control  # 记录切换前的机械臂控制器
    arm.arm_control = _choose(  # 选择机械臂控制器
        f"{label} arm controller",  # 提示文字
        controllers,  # 候选控制器
        default=arm.arm_control,  # 默认当前值
    )
    if arm.arm_control != prev_arm_control:  # 若控制器发生更换
        arm.arm_control_config.clear()  # 清空旧控制器配置，避免参数不匹配

    _edit_arm_backend(label, arm)  # 编辑机械臂控制后端
    _edit_gripper_controller(label, arm, controllers)  # 编辑夹爪控制器
    return arm  # 返回编辑后的臂规格


def _edit_arm_backend(label: str, arm: ArmSpec) -> None:  # 编辑机械臂控制后端
    if controller_supports_backend(arm.arm_control):  # 若当前控制器支持多后端
        set_arm_backend(  # 让用户选择后端并写入规格
            arm,  # 目标臂规格
            _choose(  # 选择后端
                f"{label} arm controller backend",  # 提示文字
                list(POSE_BACKENDS),  # 候选后端列表
                default=arm_backend(arm),  # 默认当前后端
            ),
        )
        return  # 支持切换则结束
    set_arm_backend(arm, POSE_BACKENDS[0])  # 不支持切换时固定为第一个后端


def _edit_gripper_controller(  # 编辑夹爪控制器
    label: str,  # 臂标签
    arm: ArmSpec,  # 目标臂规格
    controllers: list[str],  # 全部控制器列表
) -> None:  # 无返回值
    grip_ctrls = [controller for controller in controllers if controller.startswith("joint_")]  # 取所有关节类控制器作为夹爪候选
    if not grip_ctrls:  # 没有关节类控制器
        return  # 直接返回
    arm.gripper_control = _choose(  # 选择夹爪控制器
        f"{label} gripper controller",  # 提示文字
        grip_ctrls,  # 候选夹爪控制器
        default=arm.gripper_control,  # 默认当前值
    )


def _edit_robot(spec: BuilderSpec) -> None:  # 交互式编辑机器人整体配置
    spec.type_of_robot = _choose(  # 选择单臂或双臂
        "Robot type",  # 提示文字
        ["single", "bimanual"],  # 候选类型
        default=spec.type_of_robot,  # 默认当前值
    )  # type: ignore[assignment]  # 忽略字面量类型窄化告警
    # 上行的 type: ignore 为原有类型检查指令，保持不动。

    manip_kinds = {info.key: info.kind for info in manipulator_infos()}  # 构建机械臂键到种类的映射
    manipulators = available_manipulators()  # 查询可用机械臂
    grippers = available_grippers()  # 查询可用夹爪
    controllers = available_controllers()  # 查询可用控制器
    edit_args = {  # 汇总编辑参数
        "manipulators": manipulators,  # 机械臂候选
        "grippers": grippers,  # 夹爪候选
        "controllers": controllers,  # 控制器候选
        "manip_kinds": manip_kinds,  # 机械臂种类映射
    }

    if spec.type_of_robot == "single":  # 单臂模式
        spec.single = _edit_arm("Single", spec.single, **edit_args)  # 编辑单臂配置
        spec.left = None  # 清空左臂
        spec.right = None  # 清空右臂
        return  # 结束

    spec.left = _edit_arm("Left", spec.left, **edit_args)  # 编辑左臂
    spec.right = _edit_arm("Right", spec.right, **edit_args)  # 编辑右臂
    spec.single = None  # 双臂模式下清空单臂字段


def _edit_sim(spec: BuilderSpec) -> None:  # 交互式编辑仿真参数
    raw = input(f"\nControl Hz (current {spec.control_hz}): ").strip()  # 读取控制频率
    if raw:  # 非空才更新
        spec.control_hz = int(raw)  # 转为整数写入
    raw = input(f"n_envs (current {spec.n_envs}): ").strip()  # 读取并行环境数
    if raw:  # 非空才更新
        spec.n_envs = int(raw)  # 转为整数写入
    raw = input(  # 读取性能模式开关
        f"performance_mode (0/1, current {int(spec.performance_mode)}): ",  # 展示当前布尔值对应的 0/1
    ).strip()  # 去空白
    if raw:  # 非空才更新
        spec.performance_mode = bool(int(raw))  # 将 0/1 转为布尔


def _edit_input_device(spec: BuilderSpec) -> None:  # 交互式编辑输入设备
    raw = input(  # 读取输入设备名称
        f"input_device [keyboard|spacemouse|vive_controller|vive_tracker|none] (current {spec.input_device}): ",  # 展示可选值与当前值
    ).strip()  # 去空白
    if raw:  # 非空才更新
        spec.input_device = raw  # 写入输入设备


def run_simple_builder() -> BuilderSpec:  # 运行基于纯文本提示的简易构建器
    """Run a basic prompt-based builder and return a BuilderSpec."""
    spec = default_spec()  # 先生成默认规格

    tasks = available_tasks()  # 查询可用任务
    if tasks:  # 若有可用任务
        spec.task = _choose(  # 让用户选择任务
            "Task",  # 提示文字
            tasks,  # 任务候选
            default=spec.task if spec.task in tasks else None,  # 当前任务在候选内则作为默认
        )

    _edit_robot(spec)  # 编辑机器人配置
    _edit_sim(spec)  # 编辑仿真参数
    _edit_input_device(spec)  # 编辑输入设备
    return spec  # 返回最终规格
