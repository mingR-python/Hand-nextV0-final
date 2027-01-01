"""Direct automated stack with osc_pose_abs_quat."""  # 中文释义：使用 osc_pose_abs_quat 的直接自动化堆叠采集。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import math  # 数学函数
import os  # 操作系统接口
from pathlib import Path  # 路径操作

import torch  # PyTorch 张量计算

try:  # 优先以包内路径导入
    from scripts.automated_data_collection.lift_automated import (  # 开始调用或表达式
        GraspTargetState,  # 抓取目标状态
        TcpToWristFrame,  # TCP 到手腕坐标系变换
        _action_slices,  # 动作切片读取
        _control_pos,  # 控制点位置读取
        _dynamic_grasp_target,  # 动态抓取目标
        _finish_episode,  # 回合收尾
        _fmt,  # 向量格式化
        _make_env,  # 环境创建
        _object_pos,  # 物体位置读取
        _smoothstep,  # 平滑步进
        _step_target,  # 单步目标执行
        _target_error,  # 目标误差
        _tcp_pos,  # TCP 位置读取
    )  # 从 lift 脚本导入公共辅助函数
    from scripts.automated_data_collection.utils.keyboard_gripper import (  # 导入键盘夹爪工具
        KeyboardGripperControl,  # 键盘夹爪控制
        add_keyboard_gripper_args,  # 键盘夹爪参数注册
        wrap_step_target_for_keyboard,  # 键盘夹爪包装
    )  # 导入键盘夹爪工具
    from scripts.automated_data_collection.utils.target_noise import (  # 导入目标扰动工具
        TargetNoiseState,  # 目标扰动状态
        add_target_noise_args,  # 目标扰动参数注册
    )  # 导入目标扰动工具
except ModuleNotFoundError:  # pragma: no cover - direct file execution fallback.  # 直接运行时的兜底导入
    from lift_automated import (  # type: ignore[no-redef]
        GraspTargetState,  # 从本地目录导入抓取目标状态
        TcpToWristFrame,  # 从本地目录导入 TCP 到手腕变换
        _action_slices,  # 从本地目录导入动作切片
        _control_pos,  # 从本地目录导入控制点位置
        _dynamic_grasp_target,  # 从本地目录导入动态抓取目标
        _finish_episode,  # 从本地目录导入回合收尾
        _fmt,  # 从本地目录导入向量格式化
        _make_env,  # 从本地目录导入环境创建
        _object_pos,  # 从本地目录导入物体位置
        _smoothstep,  # 从本地目录导入平滑步进
        _step_target,  # 从本地目录导入单步目标
        _target_error,  # 从本地目录导入目标误差
        _tcp_pos,  # 从本地目录导入 TCP 位置
    )  # 结束本地导入
    from utils.keyboard_gripper import (  # type: ignore[no-redef]
        KeyboardGripperControl,  # 从本地目录导入键盘夹爪控制
        add_keyboard_gripper_args,  # 从本地目录导入键盘夹爪参数
        wrap_step_target_for_keyboard,  # 从本地目录导入键盘夹爪包装
    )  # 结束本地导入
    from utils.target_noise import (  # type: ignore[no-redef]
        TargetNoiseState,  # 从本地目录导入目标扰动状态
        add_target_noise_args,  # 从本地目录导入目标扰动参数
    )  # 结束本地导入

CUBE_SIZE = 0.05  # 立方体边长（米）


def parse_args() -> argparse.Namespace:  # 解析命令行参数
    """Parse command-line arguments for the stack collector."""  # 中文释义：解析堆叠采集器的命令行参数。
    parser = argparse.ArgumentParser(description=__doc__)  # 以模块文档作为说明
    parser.add_argument("--task", default="stack")  # 任务名
    parser.add_argument("--manipulator", default="franka")  # 机械臂
    parser.add_argument("--gripper", default="umi")  # 夹爪
    parser.add_argument("--episodes", type=int, default=10)  # 回合数
    parser.add_argument("--max-attempts", type=int, default=None)  # 最大尝试次数
    parser.add_argument("--max-steps", type=int, default=520)  # 最大步数
    parser.add_argument("--control-hz", type=int, default=20)  # 控制频率
    parser.add_argument("--viewer", action="store_true")  # 是否弹窗
    parser.add_argument("--render-mode", choices=("human", "rgb_array", "none"), default="none")  # 渲染模式
    parser.add_argument("--cameras", default="front,wrist,right_side")  # 相机列表
    parser.add_argument("--modalities", default="rgb")  # 模态
    parser.add_argument("--dataset-root", type=Path, default=None)  # 数据集根目录
    parser.add_argument("--save-all", action="store_true")  # 保存所有回合
    parser.add_argument("--no-record", action="store_true")  # 禁用记录
    parser.add_argument("--print-every", type=int, default=25)  # 打印间隔
    parser.add_argument("--grasp-z-offset", type=float, default=0.0165)  # 抓取 Z 偏移
    parser.add_argument("--pregrasp-z-offset", type=float, default=0.100)  # 预抓取 Z 偏移
    parser.add_argument("--descend-start-xy", type=float, default=0.015)  # 下降起始 XY
    parser.add_argument("--descend-end-xy", type=float, default=0.006)  # 下降结束 XY
    parser.add_argument("--descend-progress-step", type=float, default=0.025)  # 下降进度步长
    parser.add_argument("--reach-tolerance", type=float, default=0.025)  # 到达容差
    parser.add_argument("--move-to-cube-steps", type=int, default=100)  # 移向立方体步数
    parser.add_argument("--approach-transition-steps", type=int, default=20)  # 接近过渡步数
    parser.add_argument("--approach-transition-arc-height", type=float, default=0.045)  # 接近过渡弧高
    parser.add_argument("--close-steps", type=int, default=5)  # 闭合步数
    parser.add_argument("--settle-steps", type=int, default=2)  # 稳定步数
    parser.add_argument("--transport-steps", type=int, default=60)  # 搬运步数
    parser.add_argument("--transport-arc-height", type=float, default=0.105)  # 搬运弧高
    parser.add_argument("--transport-start-progress", type=float, default=0.0)  # 搬运起始进度
    parser.add_argument("--release-z-extra", type=float, default=0.012)  # 释放额外高度
    parser.add_argument("--release-steps", type=int, default=5)  # 松开步数
    parser.add_argument("--retreat-steps", type=int, default=20)  # 后退步数
    parser.add_argument("--retreat-height", type=float, default=0.080)  # 后退高度
    parser.add_argument("--contact-force-threshold", type=float, default=1e-5)  # 接触力阈值
    parser.add_argument("--contact-min-alpha", type=float, default=1.0)  # 最小接触夹爪值
    add_target_noise_args(parser)  # 注册目标扰动参数
    add_keyboard_gripper_args(parser)  # 注册键盘夹爪参数
    return parser.parse_args()  # 返回解析结果


def main() -> int:  # 运行直接自动化堆叠采集
    """Run direct automated stack collection."""  # 中文释义：运行直接自动化堆叠采集。
    args = parse_args()  # 解析参数
    if args.viewer:  # 需要弹窗
        args.render_mode = "human"  # 渲染模式设为 human
    os.environ.setdefault("PYOPENGL_PLATFORM", "glx" if args.render_mode == "human" else "egl")  # 设置 OpenGL 平台

    env = _make_env(args)  # 创建环境
    logger = None  # 记录器初始为空
    gripper_control = KeyboardGripperControl.from_args(args)  # 创建键盘夹爪控制
    original_step_target = _step_target  # 备份原始单步目标函数
    try:  # 主运行流程
        gripper_control.start()  # 启动键盘监听
        globals()["_step_target"] = wrap_step_target_for_keyboard(  # 用键盘控制包装单步函数
            original_step_target,  # 原始函数
            gripper_control,  # 键盘控制对象
        )  # 完成包装
        obs, _ = env.reset()  # 重置环境
        if env.horizon is not None and int(args.max_steps) > int(env.horizon):  # 步数超环境上限
            env.horizon = int(args.max_steps)  # 放宽上限

        if not args.no_record:  # 需要记录
            from dexsuite.utils.lerobot_logger import LeRobotLogger  # 导入记录器

            logger = LeRobotLogger(task=args.task, env=env, root_dir=args.dataset_root)  # 创建记录器

        slices = _action_slices(env)  # 获取动作切片
        low = torch.as_tensor(env.action_space.low, dtype=torch.float32, device=env.device)  # 动作下界
        high = torch.as_tensor(env.action_space.high, dtype=torch.float32, device=env.device)  # 动作上界

        successes = 0  # 成功计数
        dropped = 0  # 丢弃计数
        attempts = 0  # 尝试计数
        saved = 0  # 保存计数
        max_attempts = args.max_attempts or max(args.episodes, args.episodes * 5)  # 最大尝试次数

        while successes < args.episodes and attempts < max_attempts:  # 主回合循环
            if attempts > 0:  # 非首个回合
                obs, _ = env.reset()  # 重置环境
            episode = attempts  # 回合编号
            attempts += 1  # 尝试计数加一

            frame = TcpToWristFrame.from_obs(obs, env.device)  # 坐标系变换
            print(  # 打印信息
                f"episode={episode} tcp={_fmt(_tcp_pos(obs, env.device))} "  # 格式化文本片段
                f"a={_fmt(_object_pos(obs, 'cube_a_pos', env.device))} "  # 格式化文本片段
                f"b={_fmt(_object_pos(obs, 'cube_b_pos', env.device))} "  # 格式化文本片段
                f"c={_fmt(_object_pos(obs, 'cube_c_pos', env.device))}",  # 格式化文本片段
            )  # 打印回合信息

            success, obs, saved_now = _run_episode(  # 运行一个回合
                env,  # 环境对象
                obs,  # 观测字典
                args,  # 命令行参数
                frame,  # 坐标系变换
                slices,  # 动作切片
                low,  # 动作下界
                high,  # 动作上界
                logger,  # 记录器
                episode,  # 回合编号
            )  # 执行回合
            saved += saved_now  # 累计保存数
            if success:  # 若成功
                successes += 1  # 成功计数加一
                print(f"episode={episode} success")  # 打印成功
            else:  # 否则
                dropped += 1  # 丢弃计数加一
                print(f"episode={episode} dropped")  # 打印丢弃

        print(  # 打印信息
            f"done successes={successes} dropped={dropped} attempts={attempts}"  # 格式化文本片段
            + (f" saved={saved}" if logger is not None else " no_record=True"),  # 续行说明
        )  # 打印完成统计
        return 0  # 返回成功
    finally:  # 无论成功失败都要清理
        if logger is not None:  # 记录器存在
            logger.close()  # 关闭记录器
        globals()["_step_target"] = original_step_target  # 恢复原始单步函数
        gripper_control.close()  # 关闭键盘监听
        env.close()  # 关闭环境


def _run_episode(  # 执行单个堆叠回合
    env,  # 环境对象
    obs: dict,  # 观测字典参数
    args: argparse.Namespace,  # 命令行参数
    frame: TcpToWristFrame,  # 坐标系变换参数
    slices,  # 动作切片
    low: torch.Tensor,  # 动作下界张量
    high: torch.Tensor,  # 动作上界张量
    logger,  # 记录器
    episode: int,  # 回合编号参数
) -> tuple[bool, dict, int]:  # 返回成功标志、观测与保存数
    step_idx = 0  # 步编号初始化
    target_noise = TargetNoiseState.from_args(args, episode=episode)  # 目标扰动
    obs, step_idx, success = _stack_cube(  # 先堆 b 到 a
        env,  # 环境对象
        obs,  # 观测字典
        args,  # 命令行参数
        frame,  # 坐标系变换
        slices,  # 动作切片
        low,  # 动作下界
        high,  # 动作上界
        logger,  # 记录器
        episode,  # 回合编号
        step_idx,  # 步编号
        held_key="cube_b_pos",  # 被搬运物体
        base_key="cube_a_pos",  # 基底物体
        target_noise=target_noise,  # 目标扰动
    )  # 执行第一次堆叠
    if success or step_idx >= int(args.max_steps):  # 成功或超步数
        return _finish_episode(logger, args, success), obs, int(success and logger is not None)  # 结束

    obs, step_idx, success = _stack_cube(  # 再堆 c 到 b
        env,  # 环境对象
        obs,  # 观测字典
        args,  # 命令行参数
        frame,  # 坐标系变换
        slices,  # 动作切片
        low,  # 动作下界
        high,  # 动作上界
        logger,  # 记录器
        episode,  # 回合编号
        step_idx,  # 步编号
        held_key="cube_c_pos",  # 被搬运物体
        base_key="cube_b_pos",  # 基底物体
        target_noise=target_noise,  # 目标扰动
    )  # 执行第二次堆叠
    return _finish_episode(logger, args, success), obs, int(success and logger is not None)  # 结束回合


def _stack_cube(  # noqa: C901, PLR0911, PLR0912  # 堆叠一个立方体
    env,  # 环境对象
    obs: dict,  # 观测字典参数
    args: argparse.Namespace,  # 命令行参数
    frame: TcpToWristFrame,  # 坐标系变换参数
    slices,  # 动作切片
    low: torch.Tensor,  # 动作下界张量
    high: torch.Tensor,  # 动作上界张量
    logger,  # 记录器
    episode: int,  # 回合编号参数
    step_idx: int,  # 步编号参数
    *,  # 仅关键字参数分隔
    held_key: str,  # 被搬运物体键名参数
    base_key: str,  # 基底键名参数
    target_noise: TargetNoiseState,  # 目标扰动参数
) -> tuple[dict, int, bool]:  # 返回观测、步编号与成功标志
    grasp_target = _cube_target(obs, args, held_key, env.device)  # 抓取目标
    grasp_state = GraspTargetState()  # 抓取目标状态
    pregrasp_target = grasp_target.detach().clone()  # 预抓取目标
    pregrasp_target[2] += float(args.pregrasp_z_offset)  # 抬高预抓取点

    obs, step_idx, success = _run_arc_segment(  # 接近过渡段
        env,  # 环境对象
        obs,  # 观测字典
        args,  # 命令行参数
        frame,  # 坐标系变换
        slices,  # 动作切片
        low,  # 动作下界
        high,  # 动作上界
        logger,  # 记录器
        episode,  # 回合编号
        step_idx,  # 步编号
        f"{held_key}:approach_transition",  # 阶段名
        _tcp_pos(obs, env.device).detach().clone(),  # 起点
        pregrasp_target,  # 终点
        int(args.approach_transition_steps),  # 步数
        grip_alpha=0.0,  # 夹爪全开
        arc_height=float(args.approach_transition_arc_height),  # 弧高
        start_progress=0.0,  # 起始进度
        target_noise=target_noise,  # 目标扰动
    )  # 执行过渡段
    if success or step_idx >= int(args.max_steps):  # 成功或超步数
        return obs, step_idx, success  # 结束

    reached = False  # 是否到达抓取点
    for _ in range(int(args.move_to_cube_steps)):  # 移向立方体阶段
        target = _dynamic_grasp_target(  # 动态抓取目标
            obs,  # 观测字典
            args,  # 命令行参数
            grasp_target,  # 抓取目标
            env.device,  # 环境设备
            grasp_state,  # 抓取状态
            control_pos=_control_pos(env, obs, env.device),  # 控制点位置
        )  # 计算目标
        target = target_noise.apply(target, f"{held_key}:to_cube")  # 施加扰动
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            target,  # 目标位置
            grip_alpha=0.0,  # 夹爪全开
            trace=None,  # 无轨迹
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase=f"{held_key}:to_cube",  # 阶段
        )  # 执行一步
        _log_step(args, episode, step_idx, f"{held_key}:to_cube", obs, target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success:  # 若成功
            return obs, step_idx, True  # 结束
        if _target_error(env, obs, grasp_target, env.device) <= float(args.reach_tolerance):  # 到达抓取点
            reached = True  # 标记到达
            break  # 退出循环
        if step_idx >= int(args.max_steps):  # 超出步数
            return obs, step_idx, False  # 结束失败

    if not reached:  # 未到达抓取点
        return obs, step_idx, False  # 结束失败

    for i in range(int(args.close_steps)):  # 闭合夹爪阶段
        alpha = _smoothstep(i / max(float(args.close_steps - 1), 1.0))  # 闭合进度
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            grasp_target,  # 保持抓取目标
            grip_alpha=alpha,  # 逐步闭合
            trace=None,  # 无轨迹
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase=f"{held_key}:close",  # 阶段
        )  # 执行一步
        _log_step(args, episode, step_idx, f"{held_key}:close", obs, grasp_target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success:  # 若成功
            return obs, step_idx, True  # 结束
        if step_idx >= int(args.max_steps):  # 超出步数
            return obs, step_idx, False  # 结束失败

    for _ in range(int(args.settle_steps)):  # 稳定阶段
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            grasp_target,  # 保持抓取目标
            grip_alpha=1.0,  # 夹爪保持闭合
            trace=None,  # 无轨迹
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase=f"{held_key}:settle",  # 阶段
        )  # 执行一步
        _log_step(args, episode, step_idx, f"{held_key}:settle", obs, grasp_target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success or step_idx >= int(args.max_steps):  # 成功或超步数
            return obs, step_idx, success  # 结束

    control_from_cube = (  # 计算控制点相对物体偏移
        _control_pos(env, obs, env.device) - _object_pos(obs, held_key, env.device)  # 控制点减物体位置
    ).detach().clone()  # 控制点相对物体偏移
    place_center = _stack_place_center(obs, args, base_key, env.device)  # 堆叠放置中心
    release_target = place_center + control_from_cube  # 释放目标
    retreat_target = release_target.detach().clone()  # 后退目标
    retreat_target[2] += float(args.retreat_height)  # 后退目标抬高

    obs, step_idx, success = _run_arc_segment(  # 搬运弧线段
        env,  # 环境对象
        obs,  # 观测字典
        args,  # 命令行参数
        frame,  # 坐标系变换
        slices,  # 动作切片
        low,  # 动作下界
        high,  # 动作上界
        logger,  # 记录器
        episode,  # 回合编号
        step_idx,  # 步编号
        f"{held_key}:transport",  # 阶段名
        grasp_target,  # 起点
        release_target,  # 终点
        int(args.transport_steps),  # 步数
        grip_alpha=1.0,  # 夹爪保持闭合
        arc_height=float(args.transport_arc_height),  # 弧高
        start_progress=float(args.transport_start_progress),  # 起始进度
        target_noise=target_noise,  # 目标扰动
    )  # 执行搬运段
    if success or step_idx >= int(args.max_steps):  # 成功或超步数
        return obs, step_idx, success  # 结束

    release_steps = max(int(args.release_steps), 1)  # 松开步数（至少 1）
    for i in range(release_steps):  # 松开阶段
        alpha = 1.0 - _smoothstep(i / max(float(release_steps - 1), 1.0))  # 逐步松开
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            release_target,  # 释放目标
            grip_alpha=alpha,  # 逐步松开
            trace=None,  # 无轨迹
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase=f"{held_key}:release",  # 阶段
        )  # 执行一步
        _log_step(args, episode, step_idx, f"{held_key}:release", obs, release_target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success or step_idx >= int(args.max_steps):  # 成功或超步数
            return obs, step_idx, success  # 结束

    obs, step_idx, success = _run_smooth_segment(  # 后退平滑段
        env,  # 环境对象
        obs,  # 观测字典
        args,  # 命令行参数
        frame,  # 坐标系变换
        slices,  # 动作切片
        low,  # 动作下界
        high,  # 动作上界
        logger,  # 记录器
        episode,  # 回合编号
        step_idx,  # 步编号
        f"{held_key}:retreat",  # 阶段名
        release_target,  # 起点
        retreat_target,  # 终点
        int(args.retreat_steps),  # 步数
        grip_alpha=0.0,  # 夹爪全开
        target_noise=target_noise,  # 目标扰动
    )  # 执行后退段
    return obs, step_idx, success  # 返回结果


def _run_arc_segment(  # 执行一段带弧高的平滑目标
    env,  # 环境对象
    obs: dict,  # 观测字典参数
    args: argparse.Namespace,  # 命令行参数
    frame: TcpToWristFrame,  # 坐标系变换参数
    slices,  # 动作切片
    low: torch.Tensor,  # 动作下界张量
    high: torch.Tensor,  # 动作上界张量
    logger,  # 记录器
    episode: int,  # 回合编号参数
    step_idx: int,  # 步编号参数
    phase: str,  # 阶段名参数
    start: torch.Tensor,  # 起点参数
    goal: torch.Tensor,  # 终点参数
    steps: int,  # 总步数参数
    *,  # 仅关键字参数分隔
    grip_alpha: float,  # 夹爪开合值参数
    arc_height: float,  # 弧高参数
    start_progress: float,  # 起始进度参数
    target_noise: TargetNoiseState | None = None,  # 目标扰动参数
) -> tuple[dict, int, bool]:  # 返回观测、步编号与成功标志
    num_steps = max(int(steps), 1)  # 步数（至少 1）
    for i in range(num_steps):  # 逐步执行
        target = _smooth_arc_target(  # 计算弧线目标
            start,  # 起点
            goal,  # 终点
            i,  # 步序
            num_steps,  # 总步数
            arc_height=arc_height,  # 弧高
            start_progress=start_progress,  # 起始进度
        )  # 得到目标
        if target_noise is not None:  # 有扰动
            target = target_noise.apply(target, phase, final=i >= num_steps - 1)  # 施加扰动
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            target,  # 目标位置
            grip_alpha=grip_alpha,  # 夹爪值
            trace=None,  # 无轨迹
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase=phase,  # 阶段
        )  # 执行一步
        _log_step(args, episode, step_idx, phase, obs, target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success or step_idx >= int(args.max_steps):  # 成功或超步数
            return obs, step_idx, success  # 结束
    return obs, step_idx, False  # 未成功


def _run_smooth_segment(  # 执行一段平滑直线目标
    env,  # 环境对象
    obs: dict,  # 观测字典参数
    args: argparse.Namespace,  # 命令行参数
    frame: TcpToWristFrame,  # 坐标系变换参数
    slices,  # 动作切片
    low: torch.Tensor,  # 动作下界张量
    high: torch.Tensor,  # 动作上界张量
    logger,  # 记录器
    episode: int,  # 回合编号参数
    step_idx: int,  # 步编号参数
    phase: str,  # 阶段名参数
    start: torch.Tensor,  # 起点参数
    goal: torch.Tensor,  # 终点参数
    steps: int,  # 总步数参数
    *,  # 仅关键字参数分隔
    grip_alpha: float,  # 夹爪开合值参数
    target_noise: TargetNoiseState | None = None,  # 目标扰动参数
) -> tuple[dict, int, bool]:  # 返回观测、步编号与成功标志
    num_steps = max(int(steps), 1)  # 步数（至少 1）
    for i in range(num_steps):  # 逐步执行
        target = _smooth_line_target(start, goal, i, num_steps)  # 计算直线目标
        if target_noise is not None:  # 有扰动
            target = target_noise.apply(target, phase, final=i >= num_steps - 1)  # 施加扰动
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            target,  # 目标位置
            grip_alpha=grip_alpha,  # 夹爪值
            trace=None,  # 无轨迹
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase=phase,  # 阶段
        )  # 执行一步
        _log_step(args, episode, step_idx, phase, obs, target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success or step_idx >= int(args.max_steps):  # 成功或超步数
            return obs, step_idx, success  # 结束
    return obs, step_idx, False  # 未成功


def _smooth_line_target(  # 计算平滑直线目标
    start: torch.Tensor,  # 起点参数
    goal: torch.Tensor,  # 终点参数
    step: int,  # 步序参数
    steps: int,  # 总步数参数
) -> torch.Tensor:  # 返回目标张量
    u = _smooth_progress(step, steps, start_progress=0.0)  # 平滑进度
    target = (1.0 - u) * start + u * goal  # 线性插值
    if step >= max(int(steps), 1) - 1:  # 末步
        target = goal.detach().clone()  # 精确落在终点
    return target.contiguous()  # 返回连续张量


def _smooth_arc_target(  # 计算带正弦弧高的目标
    start: torch.Tensor,  # 起点参数
    goal: torch.Tensor,  # 终点参数
    step: int,  # 步序参数
    steps: int,  # 总步数参数
    *,  # 仅关键字参数分隔
    arc_height: float,  # 弧高参数
    start_progress: float,  # 起始进度参数
) -> torch.Tensor:  # 返回目标张量
    u = _smooth_progress(step, steps, start_progress=start_progress)  # 平滑进度
    target = (1.0 - u) * start + u * goal  # 线性插值
    target = target.detach().clone()  # 脱离计算图
    target[2] += max(float(arc_height), 0.0) * math.sin(math.pi * u)  # 叠加正弦弧高
    if step >= max(int(steps), 1) - 1:  # 末步
        target = goal.detach().clone()  # 精确落在终点
    return target.contiguous()  # 返回连续张量


def _smooth_progress(  # 计算 smootherstep 进度
    step: int,  # 步序参数
    steps: int,  # 总步数参数
    *,  # 仅关键字参数分隔
    start_progress: float,  # 起始进度参数
) -> float:  # 返回进度值
    denom = max(int(steps), 1)  # 总步数
    t = float(step + 1) / float(denom)  # 归一化进度
    smooth = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)  # smootherstep 平滑
    start_u = max(0.0, min(float(start_progress), 0.25))  # 起始进度
    return start_u + (1.0 - start_u) * smooth  # 融合起始与平滑进度


def _cube_target(  # 计算立方体抓取目标
    obs: dict,  # 观测字典参数
    args: argparse.Namespace,  # 命令行参数
    key: str,  # 键名参数
    device: torch.device,  # 计算设备参数
) -> torch.Tensor:  # 返回抓取目标
    target = _object_pos(obs, key, device)  # 读取物体位置
    target = target.detach().clone()  # 脱离计算图
    target[2] += float(args.grasp_z_offset)  # 加抓取 Z 偏移
    return target  # 返回目标


def _stack_place_center(  # 计算基底上方的放置中心
    obs: dict,  # 观测字典参数
    args: argparse.Namespace,  # 命令行参数
    base_key: str,  # 基底键名参数
    device: torch.device,  # 计算设备参数
) -> torch.Tensor:  # 返回放置中心
    base = _object_pos(obs, base_key, device)  # 读取基底位置
    target = base.detach().clone()  # 脱离计算图
    target[2] += CUBE_SIZE + float(args.release_z_extra)  # 抬到一个立方体高度
    return target  # 返回目标


def _stack_errors(obs: dict, device: torch.device) -> tuple[float, float, float, float]:  # 计算堆叠误差
    a = _object_pos(obs, "cube_a_pos", device)  # 基座 a
    b = _object_pos(obs, "cube_b_pos", device)  # 中间 b
    c = _object_pos(obs, "cube_c_pos", device)  # 顶层 c
    b_xy = float(torch.linalg.norm(a[:2] - b[:2]))  # a 与 b 水平误差
    b_z = float(b[2] - (a[2] + CUBE_SIZE))  # b 相对 a 的高度误差
    c_xy = float(torch.linalg.norm(b[:2] - c[:2]))  # b 与 c 水平误差
    c_z = float(c[2] - (b[2] + CUBE_SIZE))  # c 相对 b 的高度误差
    return b_xy, b_z, c_xy, c_z  # 返回四项误差


def _log_step(  # 按间隔打印步信息
    args: argparse.Namespace,  # 命令行参数
    episode: int,  # 回合编号参数
    step_idx: int,  # 步编号参数
    phase: str,  # 阶段名参数
    obs: dict,  # 观测字典参数
    target: torch.Tensor,  # 目标张量参数
    success: bool,  # 成功标志参数
) -> None:  # 无返回值
    if step_idx % max(1, int(args.print_every)) != 0:  # 未到打印间隔
        return  # 直接返回
    tcp = _tcp_pos(obs, target.device)  # 读取 TCP 位置
    b_xy, b_z, c_xy, c_z = _stack_errors(obs, target.device)  # 计算堆叠误差
    print(  # 打印信息
        f"episode={episode} step={step_idx} phase={phase} "  # 格式化文本片段
        f"target_err={float(torch.linalg.norm(tcp - target)):.4f} "  # 格式化文本片段
        f"b_xy={b_xy:.4f} b_z={b_z:+.4f} "  # 格式化文本片段
        f"c_xy={c_xy:.4f} c_z={c_z:+.4f} success={success}",  # 格式化文本片段
    )  # 打印步信息


if __name__ == "__main__":  # 作为脚本直接执行
    raise SystemExit(main())  # 运行 main 并退出
