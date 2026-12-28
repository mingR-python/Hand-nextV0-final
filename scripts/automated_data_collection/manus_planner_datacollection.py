"""Run an automated planner while commanding the gripper from Manus."""
# 中文释义：运行自动化规划器，同时由 Manus 数据手套驱动夹爪。

from __future__ import annotations  # 启用延迟注解求值

import contextlib  # 上下文管理工具
import os  # 操作系统接口
from collections.abc import Sequence  # 序列抽象基类

import torch  # PyTorch 张量计算

from dexsuite.devices.manus_geort import ManusGeort  # 导入 Manus 数据手套设备

try:  # 优先以包内路径导入
    from scripts.automated_data_collection.reach_automated import ReachPlanner  # 导入触达规划器
    from scripts.automated_data_collection.utils.runner import (
        ArmTargetFilter,  # 机械臂目标滤波器
        GripperProfile,  # 夹爪配置
        TargetNoiseState,  # 目标扰动状态
        TcpToWristFrame,  # TCP 到手腕坐标系变换
        _action_slices,  # 动作切片获取
        _capture_video_frame,  # 视频帧抓取
        _make_action,  # 动作构造
        _make_env,  # 环境创建
        _save_video,  # 视频保存
        _smooth_arm_action,  # 机械臂动作平滑
        _target_orientation,  # 目标姿态
        _task_summary,  # 任务摘要
        _tune_args,  # 参数微调
        make_parser,  # 解析器创建
        tcp_pos,  # TCP 位置读取
    )
except ModuleNotFoundError:  # pragma: no cover - direct file execution fallback.  # 直接运行本文件时的兜底导入
    from reach_automated import ReachPlanner  # type: ignore[no-redef]  # 从本地目录导入触达规划器
    from utils.runner import (  # type: ignore[no-redef]  # 从本地目录导入运行器工具
        ArmTargetFilter,  # 机械臂目标滤波器
        GripperProfile,  # 夹爪配置
        TargetNoiseState,  # 目标扰动状态
        TcpToWristFrame,  # TCP 到手腕坐标系变换
        _action_slices,  # 动作切片获取
        _capture_video_frame,  # 视频帧抓取
        _make_action,  # 动作构造
        _make_env,  # 环境创建
        _save_video,  # 视频保存
        _smooth_arm_action,  # 机械臂动作平滑
        _target_orientation,  # 目标姿态
        _task_summary,  # 任务摘要
        _tune_args,  # 参数微调
        make_parser,  # 解析器创建
        tcp_pos,  # TCP 位置读取
    )

PLANNERS = {"reach": ReachPlanner}  # 任务到规划器类的映射


def _manus_gripper_action(
    manus: ManusGeort,
    *,
    width: int,
    low: torch.Tensor,
    high: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    q = torch.as_tensor(manus.get_action(), dtype=torch.float32, device=device).reshape(-1)  # 读取 Manus 动作并展平
    if q.numel() < width:  # 维度不足
        q = torch.cat((q, torch.zeros(width - q.numel(), dtype=torch.float32, device=device)))  # 补零
    q = q[:width]  # 截取目标宽度
    return torch.minimum(torch.maximum(q, low), high)  # 裁剪到上下界


def main(argv: Sequence[str] | None = None) -> int:  # noqa: C901
    """Run the planner with Manus driving the gripper slice."""
    # 中文释义：运行规划器，由 Manus 驱动夹爪切片。
    parser = make_parser(ReachPlanner)  # 创建解析器
    parser.set_defaults(manipulator="ur5", gripper="allegro")  # 设定默认机械臂与夹爪
    parser.add_argument("--manus-url", default="ws://127.0.0.1:8767")  # Manus 连接地址参数
    args = parser.parse_args(None if argv is None else list(argv))  # 解析参数
    if args.task not in PLANNERS:  # 任务无对应规划器
        supported = ", ".join(sorted(PLANNERS))  # 列出支持的任务
        raise ValueError(f"No shared automated planner for task {args.task!r}. Supported: {supported}.")  # 报错
    planner_cls = PLANNERS[args.task]  # 取规划器类
    if args.viewer:  # 需要弹窗
        args.render_mode = "human"  # 渲染模式设为 human
    os.environ.setdefault("PYOPENGL_PLATFORM", "glx" if args.render_mode == "human" else "egl")  # 设置 OpenGL 平台
    _tune_args(args)  # 微调参数

    env = _make_env(args)  # 创建环境
    logger = None  # 记录器初始为空
    manus = None  # Manus 设备初始为空
    try:  # 主运行流程
        obs, _info = env.reset()  # 重置环境
        if env.horizon is not None and int(args.max_steps) > int(env.horizon):  # 步数超上限
            env.horizon = int(args.max_steps)  # 放宽上限
        slices = _action_slices(env)  # 获取动作切片
        grip_width = slices.gripper.stop - slices.gripper.start  # 夹爪切片宽度
        profile = GripperProfile(env=env, gripper_name=args.gripper, task_name=args.task)  # 创建夹爪配置
        low = torch.as_tensor(env.action_space.low, dtype=torch.float32, device=env.device)  # 动作下界
        high = torch.as_tensor(env.action_space.high, dtype=torch.float32, device=env.device)  # 动作上界
        manus = ManusGeort(url=args.manus_url, expected_dim=grip_width)  # 创建 Manus 设备
        video_frames = [] if args.video_out is not None else None  # 视频帧列表（可选）

        print(  # 打印任务与设备信息
            f"task={args.task} planner={planner_cls.__name__} "
            f"manipulator={args.manipulator} gripper={args.gripper} manus={args.manus_url}",
            flush=True,  # 立即刷新输出
        )

        if args.dry_run:  # 空跑测试
            plan = planner_cls(args, profile).plan(obs)  # 构建规划
            print(f"action_dim={slices.total_dim} gripper_dim={grip_width}")  # 打印维度
            print(f"first_primitive={plan.current_name}")  # 打印首个原语
            return 0  # 返回成功

        if not args.no_record:  # 需要记录
            from dexsuite.utils.lerobot_logger import LeRobotLogger  # 导入记录器

            logger = LeRobotLogger(task=args.task, env=env, root_dir=args.dataset_root)  # 创建记录器

        max_attempts = args.max_attempts or max(args.episodes, args.episodes * 5)  # 最大尝试次数
        successes = attempts = dropped = saved = 0  # 各计数清零
        while successes < args.episodes and attempts < max_attempts:  # 主回合循环
            episode_idx = attempts  # 回合编号
            if attempts > 0:  # 非首个回合
                obs, _info = env.reset()  # 重置环境
            attempts += 1  # 尝试计数加一
            plan = planner_cls(args, profile).plan(obs)  # 构建规划
            target_quat = _target_orientation(obs, args, env.device)  # 目标姿态
            control_frame = TcpToWristFrame.from_obs(obs, env.device)  # 坐标系变换
            arm_filter = ArmTargetFilter(args, tcp_pos(obs).to(env.device))  # 目标滤波器
            target_noise = TargetNoiseState.from_args(args, episode=episode_idx)  # 目标扰动
            prev_action = None  # 上一动作初始为空
            print(f"episode={episode_idx} plan_start={plan.current_name}")  # 打印回合起始

            for step_idx in range(args.max_steps):  # 步循环
                primitive_name = plan.current_name  # 当前原语名
                control_pos = profile.control_pos(obs).to(env.device)  # 控制点位置
                command = plan.command(obs, current_pos=control_pos)  # 获取指令
                target = target_noise.apply(  # 施加目标扰动
                    command.target.to(env.device),  # 指令目标
                    primitive_name,  # 原语名
                    final=plan.done,  # 是否末点
                )
                action_target = arm_filter.target(  # 滤波平滑目标
                    target,  # 目标
                    control_pos,  # 控制点
                    control_arm=command.control_arm,  # 是否控臂
                )
                action = _make_action(  # 构造动作
                    obs=obs,  # 观测
                    target=action_target,  # 目标
                    target_quat=target_quat,  # 目标姿态
                    control_frame=control_frame,  # 坐标系变换
                    grip_alpha=command.grip,  # 夹爪值
                    gripper=profile,  # 夹爪配置
                    slices=slices,  # 切片
                    low=low,  # 下界
                    high=high,  # 上界
                    arm_mode=args.arm_mode,  # 机械臂模式
                    pos_gain=args.pos_gain,  # 位置增益
                    max_pos_action=args.max_pos_action,  # 最大位置动作
                    control_arm=command.control_arm,  # 是否控臂
                )
                if command.control_arm:  # 若控臂
                    action = _smooth_arm_action(action, prev_action, slices.arm, args.arm_smoothing)  # 平滑机械臂动作
                action = action.clone()  # 克隆动作
                action[slices.gripper] = _manus_gripper_action(  # 用 Manus 覆盖夹爪切片
                    manus,  # Manus 设备
                    width=grip_width,  # 宽度
                    low=low[slices.gripper],  # 夹爪下界
                    high=high[slices.gripper],  # 夹爪上界
                    device=env.device,  # 设备
                )

                with torch.no_grad():  # 关闭梯度
                    next_obs, reward, terminated, truncated, info = env.step(action)  # 环境执行一步
                if video_frames is not None and step_idx % max(1, args.video_every) == 0:  # 采样视频帧
                    frame = _capture_video_frame(env, args.video_camera)  # 抓取帧
                    if frame is not None:  # 帧有效
                        video_frames.append(frame)  # 追加帧
                prev_action = action.detach().clone()  # 缓存上一动作

                if logger is not None:  # 记录器存在
                    logger.add_step_pre(  # 记录一步
                        obs_before=obs,  # 步前观测
                        action=action,  # 动作
                        reward=reward,  # 奖励
                        terminated=terminated,  # 终止标志
                        truncated=truncated,  # 截断标志
                        info=info,  # 附加信息
                    )

                success = bool(torch.as_tensor(info.get("success", False)).reshape(-1)[0])  # 提取成功标志
                is_done = bool(torch.as_tensor(terminated).reshape(-1)[0]) or bool(  # 是否结束
                    torch.as_tensor(truncated).reshape(-1)[0],
                )
                if step_idx % max(1, args.print_every) == 0:  # 按间隔打印
                    err = float(torch.linalg.norm(control_pos - target))  # 控制点误差
                    print(  # 打印步信息
                        f"episode={episode_idx} step={step_idx} primitive={primitive_name} "
                        f"err={err:.4f} success={success} "
                        f"reward={float(torch.as_tensor(reward).reshape(-1)[0]):+.4f}"
                        f"{_task_summary(args.task, obs)}",
                    )

                obs = next_obs  # 更新观测
                if success:  # 若成功
                    successes += 1  # 成功计数加一
                    if logger is not None:  # 记录器存在
                        logger.save_episode()  # 保存回合
                        saved += 1  # 保存计数加一
                    print(f"episode={episode_idx} saved success")  # 打印保存成功
                    break  # 跳出步循环
                if is_done or plan.done:  # 若结束或规划完成
                    if logger is not None and args.save_all:  # 保存所有回合
                        logger.save_episode()  # 保存回合
                        saved += 1  # 保存计数加一
                    elif logger is not None:  # 否则清空
                        logger.clear_buffer()  # 清空缓冲
                    dropped += 1  # 丢弃计数加一
                    print(f"episode={episode_idx} dropped")  # 打印丢弃
                    break  # 跳出步循环
            else:  # 步循环未因 break 退出
                if logger is not None:  # 记录器存在
                    logger.clear_buffer()  # 清空缓冲
                dropped += 1  # 丢弃计数加一
                print(f"episode={episode_idx} dropped max_steps")  # 打印丢弃原因

        if video_frames is not None and args.video_out is not None:  # 需要保存视频
            _save_video(args.video_out, video_frames, fps=float(args.control_hz) / args.video_every)  # 保存视频
        print(f"done saved={saved} successes={successes} dropped={dropped} attempts={attempts}")  # 打印完成统计
        return 0  # 返回成功
    finally:  # 无论成功失败都要清理
        if logger is not None:  # 记录器存在
            logger.close()  # 关闭记录器
        if manus is not None:  # Manus 存在
            with contextlib.suppress(Exception):  # 忽略关闭异常
                manus.close()  # 关闭 Manus
        env.close()  # 关闭环境


if __name__ == "__main__":
    raise SystemExit(main())  # 作为脚本直接执行时运行 main 并退出
