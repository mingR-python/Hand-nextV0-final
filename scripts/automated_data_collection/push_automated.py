"""Direct automated push with osc_pose_abs_quat.

The push contact is chosen from the cube orientation. The robot approaches the
rotated face opposite the goal direction, then pushes through the goal with a
single low, smooth target sequence.
"""

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import math  # 数学函数
import os  # 操作系统接口
from dataclasses import dataclass  # 数据类装饰器
from pathlib import Path  # 路径操作

import torch  # PyTorch 张量计算

from dexsuite.utils.orientation_utils import quat_to_rotmat_wxyz_torch  # 四元数转旋转矩阵

try:  # 优先以包内路径导入
    from scripts.automated_data_collection.lift_automated import (  # 开始调用或表达式
        TcpToWristFrame,  # TCP 到手腕坐标系变换
        _action_slices,  # 动作切片读取
        _control_pos,  # 控制点位置读取
        _finish_episode,  # 回合收尾
        _fmt,  # 向量格式化
        _make_env,  # 环境创建
        _object_pos,  # 物体位置读取
        _smoothstep,  # 平滑步进
        _step_target,  # 单步目标执行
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
        TcpToWristFrame,  # 从本地目录导入 TCP 到手腕变换
        _action_slices,  # 从本地目录导入动作切片
        _control_pos,  # 从本地目录导入控制点位置
        _finish_episode,  # 从本地目录导入回合收尾
        _fmt,  # 从本地目录导入向量格式化
        _make_env,  # 从本地目录导入环境创建
        _object_pos,  # 从本地目录导入物体位置
        _smoothstep,  # 从本地目录导入平滑步进
        _step_target,  # 从本地目录导入单步目标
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


@dataclass(frozen=True)  # 冻结数据类
class PushGeometry:  # 单次推动的几何目标
    """Geometry targets for one push episode."""  # 中文释义：单次推动回合的几何目标。

    cube: torch.Tensor  # 立方体中心
    goal: torch.Tensor  # 目标中心
    direction_xy: torch.Tensor  # 推动方向（XY 平面）
    face_normal_xy: torch.Tensor  # 接触面法向（XY 平面）
    precontact: torch.Tensor  # 预接触点
    contact: torch.Tensor  # 接触点
    push_end: torch.Tensor  # 推动终点
    cube_yaw_rad: float  # 立方体偏航角（弧度）


def parse_args() -> argparse.Namespace:  # 解析命令行参数
    """Parse command-line arguments for the push collector."""  # 中文释义：解析推动采集器的命令行参数。
    parser = argparse.ArgumentParser(description=__doc__)  # 以模块文档作为说明
    parser.add_argument("--task", default="push")  # 任务名
    parser.add_argument("--manipulator", default="franka")  # 机械臂
    parser.add_argument("--gripper", default="umi")  # 夹爪
    parser.add_argument("--episodes", type=int, default=10)  # 回合数
    parser.add_argument("--max-attempts", type=int, default=None)  # 最大尝试次数
    parser.add_argument("--max-steps", type=int, default=240)  # 最大步数
    parser.add_argument("--control-hz", type=int, default=20)  # 控制频率
    parser.add_argument("--viewer", action="store_true")  # 是否弹窗
    parser.add_argument("--render-mode", choices=("human", "rgb_array", "none"), default="none")  # 渲染模式
    parser.add_argument("--cameras", default="front,wrist,right_side")  # 相机列表
    parser.add_argument("--modalities", default="rgb")  # 模态
    parser.add_argument("--dataset-root", type=Path, default=None)  # 数据集根目录
    parser.add_argument("--save-all", action="store_true")  # 保存所有回合
    parser.add_argument("--no-record", action="store_true")  # 禁用记录
    parser.add_argument("--print-every", type=int, default=25)  # 打印间隔
    parser.add_argument("--push-z-offset", type=float, default=0.0)  # 推动 Z 偏移
    parser.add_argument("--contact-margin", type=float, default=0.004)  # 接触余量
    parser.add_argument("--approach-backoff", type=float, default=0.075)  # 接近退避距离
    parser.add_argument("--push-overshoot", type=float, default=0.040)  # 推动过冲量
    parser.add_argument("--approach-steps", type=int, default=80)  # 接近段步数
    parser.add_argument("--approach-arc-height", type=float, default=0.045)  # 接近弧高
    parser.add_argument("--contact-steps", type=int, default=20)  # 接触段步数
    parser.add_argument("--push-steps", type=int, default=70)  # 推动段步数
    parser.add_argument("--hold-steps", type=int, default=10)  # 保持段步数
    parser.add_argument("--start-progress", type=float, default=0.02)  # 起始进度
    parser.add_argument("--push-grip-alpha", type=float, default=0.35)  # 推动时夹爪开合值
    add_target_noise_args(parser)  # 注册目标扰动参数
    add_keyboard_gripper_args(parser)  # 注册键盘夹爪参数
    return parser.parse_args()  # 返回解析结果


def main() -> int:  # 运行直接自动化推动采集
    """Run direct automated push collection."""  # 中文释义：运行直接自动化推动采集。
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
            geom = _push_geometry(obs, args, env.device)  # 计算推动几何
            print(  # 打印信息
                f"episode={episode} tcp={_fmt(_tcp_pos(obs, env.device))} "  # 格式化文本片段
                f"cube={_fmt(geom.cube)} goal={_fmt(geom.goal)} "  # 格式化文本片段
                f"dir={_fmt2(geom.direction_xy)} face={_fmt2(geom.face_normal_xy)} "  # 格式化文本片段
                f"yaw={math.degrees(geom.cube_yaw_rad):+.1f}deg",  # 格式化文本片段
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


def _run_episode(  # 执行单个推动回合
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

    geom = _push_geometry(obs, args, env.device)  # 计算推动几何
    approach_start = _control_pos(env, obs, env.device).detach().clone()  # 接近起点
    obs, step_idx, success = _run_segment(  # 接近段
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
        "push:approach",  # 阶段名
        approach_start,  # 起点
        geom.precontact,  # 终点
        int(args.approach_steps),  # 步数
        grip_alpha=float(args.push_grip_alpha),  # 夹爪值
        arc_height=float(args.approach_arc_height),  # 弧高
        target_noise=target_noise,  # 目标扰动
    )  # 执行接近段
    if success or step_idx >= int(args.max_steps):  # 成功或超步数
        return _finish_episode(logger, args, success), obs, int(success and logger is not None)  # 结束

    geom = _push_geometry(obs, args, env.device)  # 重新计算几何
    contact_start = _control_pos(env, obs, env.device).detach().clone()  # 接触起点
    obs, step_idx, success = _run_segment(  # 接触段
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
        "push:contact",  # 阶段名
        contact_start,  # 起点
        geom.contact,  # 终点
        int(args.contact_steps),  # 步数
        grip_alpha=float(args.push_grip_alpha),  # 夹爪值
        arc_height=0.0,  # 无弧高
        target_noise=target_noise,  # 目标扰动
    )  # 执行接触段
    if success or step_idx >= int(args.max_steps):  # 成功或超步数
        return _finish_episode(logger, args, success), obs, int(success and logger is not None)  # 结束

    geom = _push_geometry(obs, args, env.device)  # 重新计算几何
    push_start = _control_pos(env, obs, env.device).detach().clone()  # 推动起点
    obs, step_idx, success = _run_segment(  # 推动段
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
        "push:through",  # 阶段名
        push_start,  # 起点
        geom.push_end,  # 终点
        int(args.push_steps),  # 步数
        grip_alpha=float(args.push_grip_alpha),  # 夹爪值
        arc_height=0.0,  # 无弧高
        target_noise=target_noise,  # 目标扰动
    )  # 执行推动段
    if success or step_idx >= int(args.max_steps):  # 成功或超步数
        return _finish_episode(logger, args, success), obs, int(success and logger is not None)  # 结束

    for _ in range(int(args.hold_steps)):  # 保持段
        target = target_noise.apply(geom.push_end, "push:hold")  # 施加目标扰动
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            target,  # 目标位置
            grip_alpha=float(args.push_grip_alpha),  # 夹爪值
            trace=None,  # 无轨迹
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase="push:hold",  # 阶段
        )  # 执行一步
        _log_step(args, episode, step_idx, "push:hold", obs, target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success or step_idx >= int(args.max_steps):  # 成功或超步数
            break  # 结束保持

    return _finish_episode(logger, args, success), obs, int(success and logger is not None)  # 结束回合


def _run_segment(  # 执行一段平滑目标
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
    target_noise: TargetNoiseState | None = None,  # 目标扰动参数
) -> tuple[dict, int, bool]:  # 返回观测、步编号与成功标志
    num_steps = max(int(steps), 1)  # 步数（至少 1）
    for i in range(num_steps):  # 逐步执行
        target = _smooth_target(  # 计算平滑目标
            start,  # 起点
            goal,  # 终点
            i,  # 步序
            num_steps,  # 总步数
            start_progress=float(args.start_progress),  # 起始进度
            arc_height=arc_height,  # 弧高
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


def _smooth_target(  # 计算带正弦弧高的平滑目标
    start: torch.Tensor,  # 起点参数
    goal: torch.Tensor,  # 终点参数
    step: int,  # 步序参数
    steps: int,  # 总步数参数
    *,  # 仅关键字参数分隔
    start_progress: float,  # 起始进度参数
    arc_height: float,  # 弧高参数
) -> torch.Tensor:  # 返回目标张量
    denom = max(int(steps), 1)  # 总步数
    t = float(step + 1) / float(denom)  # 归一化进度
    start_u = max(0.0, min(float(start_progress), 0.25))  # 起始进度
    u = start_u + (1.0 - start_u) * _smoothstep(t)  # 平滑进度
    target = (1.0 - u) * start + u * goal  # 线性插值
    target = target.detach().clone()  # 脱离计算图
    target[2] += max(float(arc_height), 0.0) * math.sin(math.pi * u)  # 叠加正弦弧高
    if step >= denom - 1:  # 末步
        target = goal.detach().clone()  # 精确落在终点
    return target.contiguous()  # 返回连续张量


def _push_geometry(obs: dict, args: argparse.Namespace, device: torch.device) -> PushGeometry:  # 计算推动几何
    cube = _object_pos(obs, "cube_pos", device)  # 立方体位置
    goal = _object_pos(obs, "goal_pos", device)  # 目标位置
    direction = _normalize_xy(goal[:2] - cube[:2], fallback=(0.0, -1.0), device=device)  # 推动方向
    face_normal = _push_face_normal(obs, direction, device)  # 接触面法向

    half = 0.5 * CUBE_SIZE  # 半边长
    contact_radius = half + max(float(args.contact_margin), 0.0)  # 接触半径
    precontact_radius = half + max(float(args.approach_backoff), float(args.contact_margin))  # 预接触半径
    push_z = cube[2] + float(args.push_z_offset)  # 推动高度

    precontact = cube.detach().clone()  # 预接触点
    precontact[:2] = cube[:2] + face_normal * precontact_radius  # 沿法向偏移
    precontact[2] = push_z  # 设置高度

    contact = cube.detach().clone()  # 接触点
    contact[:2] = cube[:2] + face_normal * contact_radius  # 沿法向偏移
    contact[2] = push_z  # 设置高度

    push_end = goal.detach().clone()  # 推动终点
    push_end[:2] = goal[:2] + face_normal * contact_radius + direction * float(args.push_overshoot)  # 终点越过目标
    push_end[2] = push_z  # 设置高度

    cube_yaw = _cube_yaw(obs, device)  # 立方体偏航角
    return PushGeometry(  # 返回推动几何
        cube=cube.detach().clone(),  # 立方体中心
        goal=goal.detach().clone(),  # 目标中心
        direction_xy=direction.detach().clone(),  # 推动方向
        face_normal_xy=face_normal.detach().clone(),  # 接触法向
        precontact=precontact.contiguous(),  # 预接触点
        contact=contact.contiguous(),  # 接触点
        push_end=push_end.contiguous(),  # 推动终点
        cube_yaw_rad=cube_yaw,  # 偏航角
    )  # 返回几何结果


def _push_face_normal(  # 选择逆着推动方向的接触面法向
    obs: dict,  # 观测字典参数
    push_direction_xy: torch.Tensor,  # 推动方向参数
    device: torch.device,  # 计算设备参数
) -> torch.Tensor:  # 返回接触法向
    quat = _object_quat(obs, "cube_quat", device)  # 读取立方体姿态
    rot = quat_to_rotmat_wxyz_torch(quat)  # 转为旋转矩阵
    local_x = _normalize_xy(rot[:2, 0], fallback=(1.0, 0.0), device=device)  # 局部 X 轴
    local_y = _normalize_xy(rot[:2, 1], fallback=(0.0, 1.0), device=device)  # 局部 Y 轴
    candidates = torch.stack((local_x, -local_x, local_y, -local_y), dim=0)  # 四个候选法向
    back_direction = -push_direction_xy  # 反向推动方向
    best = int(torch.argmax(candidates.matmul(back_direction)).item())  # 选取最贴合候选
    return candidates[best].contiguous()  # 返回法向


def _cube_yaw(obs: dict, device: torch.device) -> float:  # 读取立方体偏航角
    quat = _object_quat(obs, "cube_quat", device)  # 读取姿态
    rot = quat_to_rotmat_wxyz_torch(quat)  # 转为旋转矩阵
    return float(torch.atan2(rot[1, 0], rot[0, 0]))  # 由矩阵元素求偏航角


def _object_quat(obs: dict, key: str, device: torch.device) -> torch.Tensor:  # 读取物体四元数
    tensor = torch.as_tensor(obs["state"]["other"][key], dtype=torch.float32, device=device)  # 转为张量
    if tensor.ndim == 2:  # 二维批量
        tensor = tensor[0]  # 取首个样本
    quat = tensor.reshape(-1)[:4].contiguous()  # 取前四维
    return quat / torch.clamp(torch.linalg.norm(quat), min=1e-8)  # 归一化


def _normalize_xy(  # 归一化二维向量
    vec: torch.Tensor,  # 向量参数
    *,  # 仅关键字参数分隔
    fallback: tuple[float, float],  # 兜底方向参数
    device: torch.device,  # 计算设备参数
) -> torch.Tensor:  # 返回单位向量
    value = torch.as_tensor(vec, dtype=torch.float32, device=device).reshape(2)  # 转为二维张量
    norm = torch.linalg.norm(value)  # 计算范数
    if float(norm) < 1e-6:  # 范数接近零
        return torch.tensor(fallback, dtype=torch.float32, device=device)  # 返回兜底方向
    return (value / norm).contiguous()  # 返回归一化结果


def _cube_goal_distance(obs: dict, device: torch.device) -> float:  # 计算立方体到目标距离
    cube = _object_pos(obs, "cube_pos", device)  # 立方体位置
    goal = _object_pos(obs, "goal_pos", device)  # 目标位置
    return float(torch.linalg.norm(cube - goal))  # 返回欧氏距离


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
    geom = _push_geometry(obs, args, target.device)  # 重新计算几何
    print(  # 打印信息
        f"episode={episode} step={step_idx} phase={phase} "  # 格式化文本片段
        f"target_err={float(torch.linalg.norm(tcp - target)):.4f} "  # 格式化文本片段
        f"cube_goal={_cube_goal_distance(obs, target.device):.4f} "  # 格式化文本片段
        f"dir={_fmt2(geom.direction_xy)} face={_fmt2(geom.face_normal_xy)} "  # 格式化文本片段
        f"yaw={math.degrees(geom.cube_yaw_rad):+.1f}deg success={success}",  # 格式化文本片段
    )  # 打印步信息


def _fmt2(vec: torch.Tensor) -> str:  # 格式化二维向量
    values = [float(v) for v in vec.detach().cpu().reshape(-1)[:2]]  # 取前两维
    return "[" + ",".join(f"{v:+.3f}" for v in values) + "]"  # 拼接字符串


if __name__ == "__main__":  # 作为脚本直接执行
    raise SystemExit(main())  # 运行 main 并退出
