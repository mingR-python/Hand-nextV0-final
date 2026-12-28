"""Environment construction helpers for DexSuite SKRL training."""  # 模块文档字符串：用于 DexSuite SKRL 训练的环境构建辅助函数

from __future__ import annotations  # 启用延迟求值的类型注解

from typing import Any  # 导入 Any 类型，用于宽松的类型标注

import dexsuite as ds  # 导入 dexsuite 包并简写为 ds

try:  # 尝试按包结构导入配置与包装器
    from scripts.reinforcement_learning.skrl.configs import ENV_CONFIGS  # 从包绝对路径导入 ENV_CONFIGS
    from scripts.reinforcement_learning.skrl.wrappers import (  # 从包绝对路径导入包装器类
        DexsuiteLiftWrapper,  # 导入 lift 包装器
        DexsuiteReachWrapper,  # 导入 reach 包装器
        DexsuiteSortingWrapper,  # 导入分拣包装器
    )
except ModuleNotFoundError:  # 捕获模块未找到异常（直接运行脚本时）
    from configs import ENV_CONFIGS  # 从同目录 configs 模块导入 ENV_CONFIGS
    from wrappers import DexsuiteLiftWrapper, DexsuiteReachWrapper, DexsuiteSortingWrapper  # 从同目录导入包装器类


WRAPPERS = {  # 定义环境名到包装器类的映射字典
    "reach": DexsuiteReachWrapper,  # reach 环境使用 DexsuiteReachWrapper 包装器
    "lift": DexsuiteLiftWrapper,  # lift 环境使用 DexsuiteLiftWrapper 包装器
    "sorting_shape_color": DexsuiteSortingWrapper,  # 分拣环境使用 DexsuiteSortingWrapper 包装器
}


def _reach_make_kwargs(  # 定义构建 reach 任务 ds.make 参数的函数
    *,
    n_envs: int,  # 并行环境数量
    render_mode: str | None,  # 渲染模式（可为 None）
    robot_preset: str,  # 机器人预设名称
) -> dict[str, Any]:  # 返回参数字典
    """Return `ds.make` kwargs for the reach task."""  # 函数文档字符串：返回 reach 任务的 `ds.make` 关键字参数
    if robot_preset == "franka_with_gripper_normalized":  # 如果使用 franka 带夹爪归一化预设
        return {  # 返回新版 options 风格参数
            "sim": ds.options.SimOptions(control_hz=20, n_envs=n_envs),  # 构建仿真选项：控制频率 20Hz、并行环境数 n_envs
            "robot": ds.options.RobotOptions(  # 构建机器人选项
                single=ds.options.ArmOptions(  # 配置单臂选项
                    manipulator="franka_with_gripper",  # 机械臂型号为 franka 带夹爪
                    manipulator_controller=ds.options.ControllerOptions(  # 配置机械臂控制器选项
                        name="joint_position",  # 控制器名称为关节位置控制
                        config={"normalized": True},  # 配置为归一化输入
                    ),
                ),
            ),
            "render_mode": render_mode,  # 传入渲染模式
            "cameras": None,  # 相机设为 None（使用默认）
        }
    if robot_preset == "legacy_franka_robotiq":  # 如果使用旧版 franka + robotiq 预设
        return {  # 返回旧版扁平风格参数
            "manipulator": "franka",  # 机械臂型号为 franka
            "gripper": "robotiq",  # 夹爪型号为 robotiq
            "arm_control": "joint_position",  # 臂控制方式为关节位置
            "gripper_control": "joint_position",  # 夹爪控制方式为关节位置
            "n_envs": n_envs,  # 并行环境数
            "render_mode": render_mode,  # 渲染模式
            "cameras": None,  # 相机设为 None
        }
    raise ValueError(f"Unknown reach robot preset: {robot_preset}")  # 未知预设则抛出异常


def _lift_make_kwargs(  # 定义构建 lift 任务 ds.make 参数的函数
    *,
    n_envs: int,  # 并行环境数量
    render_mode: str | None,  # 渲染模式（可为 None）
    robot_preset: str,  # 机器人预设名称
) -> dict[str, Any]:  # 返回参数字典
    """Return `ds.make` kwargs for the lift task."""  # 函数文档字符串：返回 lift 任务的 `ds.make` 关键字参数
    if robot_preset in {  # 如果预设属于以下两种触觉关节位置预设之一
        "franka_umi_tactile_joint_position",  # franka + umi 触觉 + 关节位置
        "franka_umi_tactile_abs",  # franka + umi 触觉 + 绝对
    }:
        return {  # 返回新版 options 风格参数
            "sim": ds.options.SimOptions(control_hz=20, n_envs=n_envs),  # 构建仿真选项：控制频率 20Hz、并行环境数 n_envs
            "robot": ds.options.RobotOptions(  # 构建机器人选项
                type_of_robot="single",  # 机器人类型为单臂
                visualize_tcp=False,  # 不可视化 TCP（工具中心点）
                single=ds.options.ArmOptions(  # 配置单臂选项
                    manipulator="franka",  # 机械臂型号为 franka
                    gripper="umi",  # 夹爪型号为 umi
                    manipulator_controller=ds.options.ControllerOptions(  # 配置机械臂控制器选项
                        name="joint_position",  # 控制器名称为关节位置控制
                        config={"normalized": True, "clip": True},  # 归一化并裁剪输入
                    ),
                    gripper_controller=ds.options.ControllerOptions(  # 配置夹爪控制器选项
                        name="joint_position",  # 控制器名称为关节位置控制
                        config={"normalized": True, "clip": True},  # 归一化并裁剪输入
                    ),
                ),
            ),
            "render_mode": render_mode,  # 传入渲染模式
            "cameras": None,  # 相机设为 None
        }
    raise ValueError(f"Unknown lift robot preset: {robot_preset}")  # 未知预设则抛出异常


def make_dexsuite_env(  # 定义构建原始 DexSuite 环境的函数
    env_name: str,  # 环境名称
    *,
    n_envs: int,  # 并行环境数量
    render_mode: str | None = None,  # 渲染模式，默认 None
    robot_preset: str | None = None,  # 机器人预设，默认 None
):  # 返回构建出的原始环境
    """Build a raw DexSuite env from centralized presets."""  # 函数文档字符串：根据中央预设构建原始 DexSuite 环境
    env_cfg = ENV_CONFIGS[env_name]  # 取出该环境的配置
    preset = robot_preset or env_cfg.default_robot_preset  # 使用传入预设，否则使用环境默认预设
    if env_name == "reach":  # 如果是 reach 环境
        return ds.make(  # 调用 ds.make 构建环境
            env_cfg.task,  # 传入任务名
            **_reach_make_kwargs(  # 展开 reach 参数字典
                n_envs=n_envs,  # 传入并行环境数
                render_mode=render_mode,  # 传入渲染模式
                robot_preset=preset,  # 传入机器人预设
            ),
        )
    if env_name == "lift":  # 如果是 lift 环境
        env = ds.make(  # 调用 ds.make 构建环境
            env_cfg.task,  # 传入任务名
            **_lift_make_kwargs(  # 展开 lift 参数字典
                n_envs=n_envs,  # 传入并行环境数
                render_mode=render_mode,  # 传入渲染模式
                robot_preset=preset,  # 传入机器人预设
            ),
        )
        if hasattr(env.robot, "tactile") and env.robot.tactile is not None:  # 如果机器人具有触觉传感器对象
            env.robot.tactile_summary_only = True  # 只输出触觉汇总（节省观测带宽）
        return env  # 返回构建好的环境
    if env_name == "sorting_shape_color":  # 形状×颜色分拣环境
        if int(n_envs) != 1:  # 当前分拣环境只支持单环境
            raise ValueError("sorting_shape_color 目前只支持 n_envs=1。")  # 明确报错
        controller = ds.ControllerOptions("joint_position", {"normalized": False, "clip": True})  # 关节位置控制器
        robot = ds.RobotOptions(single=ds.ArmOptions(  # Franka + Allegro
            manipulator="franka",  # 机械臂
            gripper="allegro",  # 灵巧手
            manipulator_controller=controller,  # 臂控制器
            gripper_controller=controller,  # 手控制器
        ))
        try:  # 尝试使用俯视排序相机
            from scripts.sorting_demo import make_sorting_cameras  # 相机配置
            cameras = make_sorting_cameras(overhead=True)  # 俯视 RGB-D
        except Exception:  # 直接运行脚本时可能无法导入包路径
            cameras = None  # 退化到无相机
        return ds.make(  # 创建分拣环境
            env_cfg.task,  # 任务名
            robot=robot,  # 机器人配置
            n_envs=1,  # 单环境
            control_hz=env_cfg.control_hz,  # 控制频率
            cameras=cameras,  # 相机
            render_mode=render_mode,  # 渲染模式
        )
    raise ValueError(f"No SKRL environment builder registered for: {env_name}")  # 未注册的环境则抛出异常


def make_skrl_env(  # 定义构建并包装 SKRL 环境的函数
    env_name: str,  # 环境名称
    *,
    n_envs: int,  # 并行环境数量
    render_mode: str | None = None,  # 渲染模式，默认 None
    robot_preset: str | None = None,  # 机器人预设，默认 None
):  # 返回包装后的环境
    """Build and wrap a DexSuite environment for SKRL."""  # 函数文档字符串：构建并包装一个面向 SKRL 的 DexSuite 环境
    env_cfg = ENV_CONFIGS[env_name]  # 取出该环境的配置
    env = make_dexsuite_env(  # 调用构建原始环境
        env_name,  # 传入环境名称
        n_envs=n_envs,  # 传入并行环境数
        render_mode=render_mode,  # 传入渲染模式
        robot_preset=robot_preset,  # 传入机器人预设
    )
    if getattr(env, "n_envs", 1) != int(n_envs):  # 如果实际并行环境数与请求不一致
        raise RuntimeError(  # 抛出运行时异常
            f"Requested n_envs={n_envs} but env.n_envs={getattr(env, 'n_envs', None)}.",  # 错误信息说明请求值与实际值
        )
    return WRAPPERS[env_cfg.wrapper](env)  # 用对应的包装器包装原始环境并返回
