"""Run and record trajectory smoothness for the five single-arm baselines."""  # 中文释义：运行并记录五个单臂基线的轨迹平滑度。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import csv  # CSV 表格读写
import json  # JSON 读写
import os  # 操作系统接口
import sys  # 解释器参数
import tempfile  # 临时目录
import time  # 时间函数
from collections.abc import Callable  # 可调用对象抽象基类
from contextlib import contextmanager  # 上下文管理器装饰器
from pathlib import Path  # 路径操作
from types import ModuleType, SimpleNamespace  # 模块类型与简单命名空间
from typing import Any  # 任意类型标注

import torch  # PyTorch 张量计算

try:  # 优先以包内路径导入
    from scripts.automated_data_collection import (  # 导入直接采集模块
        lift_automated as lift,  # lift 直接采集模块
        pick_place_automated as pick_place,  # 抓取放置直接采集模块
        push_automated as push,  # 推动直接采集模块
        stack_automated as stack,  # 堆叠直接采集模块
    )  # 导入四个直接采集模块
except ModuleNotFoundError:  # pragma: no cover - direct file execution fallback.  # 直接运行时的兜底导入
    import lift_automated as lift  # type: ignore[no-redef]  # 本地导入 lift
    import pick_place_automated as pick_place  # type: ignore[no-redef]  # 本地导入抓取放置
    import push_automated as push  # type: ignore[no-redef]  # 本地导入推动
    import stack_automated as stack  # type: ignore[no-redef]  # 本地导入堆叠

DIRECT_TASKS: dict[str, ModuleType] = {  # 任务名到模块的映射
    "lift": lift,  # lift 任务
    "pick_place": pick_place,  # 抓取放置任务
    "push": push,  # 推动任务
    "stack": stack,  # 堆叠任务
}  # 结束映射


class StepRecorder:  # 逐步记录目标、动作与观测
    """Record executed target/action/observation deltas for one task."""  # 中文释义：记录单个任务执行的目标、动作与观测增量。

    def __init__(self, task: str, out_dir: Path) -> None:  # 初始化记录器
        """Initialize one CSV recorder for a benchmarked task."""  # 中文释义：为被基准测试的任务初始化 CSV 记录器。
        self.task = task  # 任务名
        self.rows: list[dict[str, Any]] = []  # 已记录行
        self.out_dir = out_dir  # 输出目录
        self._prev: dict[int, dict[str, torch.Tensor]] = {}  # 各回合上一步状态

    def reset_episode(self, episode: int) -> None:  # 清除单回合历史
        """Clear previous-step state for one episode."""  # 中文释义：清除单个回合的上一步状态。
        self._prev.pop(int(episode), None)  # 删除该回合缓存

    def wrap_step_target(self, fn: Callable) -> Callable:  # 包装单步目标函数以记录
        """Wrap a direct task `_step_target` function to record sent actions."""  # 中文释义：包装直接任务的单步函数以记录发送的动作。
        def wrapped(  # 定义包装函数
            env,  # 环境对象
            obs: dict,  # 观测字典参数
            slices,  # 动作切片
            low: torch.Tensor,  # 动作下界张量
            high: torch.Tensor,  # 动作上界张量
            logger,  # 记录器
            frame,  # 坐标系变换
            tcp_target: torch.Tensor,  # TCP 目标参数
            *,  # 仅关键字参数分隔
            grip_alpha: float,  # 夹爪开合值参数
            trace,  # 轨迹记录器
            episode: int,  # 回合编号参数
            step_idx: int,  # 步编号参数
            phase: str,  # 阶段名参数
        ):  # 返回包装结果
            action = _action_for_target(env, slices, low, high, frame, tcp_target, grip_alpha)  # 预先计算动作
            next_obs, success = fn(  # 调用原函数
                env,  # 环境对象
                obs,  # 观测字典
                slices,  # 动作切片
                low,  # 动作下界
                high,  # 动作上界
                logger,  # 记录器
                frame,  # 坐标系变换
                tcp_target,  # TCP 目标
                grip_alpha=grip_alpha,  # 夹爪开合值
                trace=trace,  # 轨迹记录器
                episode=episode,  # 回合编号
                step_idx=step_idx,  # 步编号
                phase=phase,  # 阶段名
            )  # 执行原单步
            self.record(  # 记录该步
                episode=episode,  # 回合编号
                step_idx=step_idx,  # 步编号
                phase=phase,  # 阶段名
                obs=next_obs,  # 记录步后观测
                target=tcp_target,  # 记录目标
                action=action,  # 记录动作
                grip_alpha=grip_alpha,  # 夹爪开合值
                success=success,  # 记录成功标志
            )  # 写入记录
            return next_obs, success  # 返回结果

        return wrapped  # 返回包装函数

    def record(  # 追加一步记录
        self,  # 当前实例
        *,  # 仅关键字参数分隔
        episode: int,  # 回合编号参数
        step_idx: int,  # 步编号参数
        phase: str,  # 阶段名参数
        obs: dict,  # 观测字典参数
        target: torch.Tensor,  # 目标张量参数
        action: torch.Tensor,  # 动作张量参数
        grip_alpha: float,  # 夹爪开合值参数
        success: bool,  # 成功标志参数
    ) -> None:  # 无返回值
        """Append one executed step and local smoothness metrics."""  # 中文释义：追加一步执行记录与局部平滑度指标。
        episode = int(episode)  # 规范回合编号
        tcp = lift._tcp_pos(obs, target.device)  # 读取 TCP 位置
        prev = self._prev.get(episode)  # 取上一步状态
        action_delta = _delta_norm(action, None if prev is None else prev["action"])  # 动作增量
        arm_delta = _delta_norm(action[:7], None if prev is None else prev["action"][:7])  # 机械臂增量
        gripper_delta = _delta_norm(action[7:], None if prev is None else prev["action"][7:])  # 夹爪增量
        target_delta = _delta_norm(target, None if prev is None else prev["target"])  # 目标增量
        tcp_delta_vec = torch.zeros_like(tcp) if prev is None else tcp - prev["tcp"]  # TCP 位移向量
        tcp_step = float(torch.linalg.norm(tcp_delta_vec))  # TCP 单步位移
        tcp_accel_step = 0.0  # TCP 单步加速度默认零
        if prev is not None:  # 非首步
            tcp_accel_step = float(torch.linalg.norm(tcp_delta_vec - prev["tcp_delta"]))  # 计算位移变化

        row: dict[str, Any] = {  # 构造记录行
            "task": self.task,  # 任务名
            "episode": episode,  # 回合编号
            "step": int(step_idx),  # 步编号
            "phase": phase,  # 阶段名
            "success": bool(success),  # 是否成功
            "grip_alpha": float(grip_alpha),  # 夹爪开合值
            "target_delta": target_delta,  # 目标增量
            "tcp_step": tcp_step,  # TCP 单步位移
            "tcp_accel_step": tcp_accel_step,  # TCP 单步加速度
            "action_delta": action_delta,  # 动作增量
            "arm_delta": arm_delta,  # 机械臂增量
            "gripper_delta": gripper_delta,  # 夹爪增量
            "target_err": float(torch.linalg.norm(tcp - target)),  # 目标误差
        }  # 结束记录行
        _add_vec(row, "target", target)  # 记录目标向量
        _add_vec(row, "tcp", tcp)  # 记录 TCP 向量
        _add_vec(row, "action", action)  # 记录动作向量
        self._add_other_positions(row, obs, target.device)  # 记录物体位置
        self.rows.append(row)  # 追加记录
        self._prev[episode] = {  # 更新上一步缓存
            "action": action.detach().clone(),  # 动作
            "target": target.detach().clone(),  # 目标
            "tcp": tcp.detach().clone(),  # TCP
            "tcp_delta": tcp_delta_vec.detach().clone(),  # TCP 位移
        }  # 结束缓存

    def _add_other_positions(self, row: dict[str, Any], obs: dict, device: torch.device) -> None:  # 记录物体位置
        other = obs.get("state", {}).get("other", {})  # 读取物体状态
        if not isinstance(other, dict):  # 非字典
            return  # 直接返回
        for key, value in sorted(other.items()):  # 遍历物体状态
            if not key.endswith("_pos"):  # 仅位置字段
                continue  # 跳过
            vec = torch.as_tensor(value, dtype=torch.float32, device=device)  # 转为张量
            if vec.ndim == 2:  # 二维批量
                vec = vec[0]  # 取首个样本
            vec = vec.reshape(-1)  # 展平
            if vec.numel() >= 3:  # 至少三维
                _add_vec(row, key, vec[:3])  # 记录前三维

    def write_csv(self) -> Path:  # 写出 CSV
        """Write recorded rows to the per-task trajectory CSV."""  # 中文释义：把记录行写入该任务的轨迹 CSV。
        path = self.out_dir / f"{self.task}_trajectory.csv"  # CSV 路径
        keys = _csv_keys(self.rows)  # 列名
        with path.open("w", newline="") as f:  # 打开文件
            writer = csv.DictWriter(f, fieldnames=keys)  # 创建字典写入器
            writer.writeheader()  # 写表头
            writer.writerows(self.rows)  # 写数据行
        return path  # 返回路径

    def summary(self, successes: int, attempts: int) -> dict[str, Any]:  # 汇总指标
        """Return aggregate success and smoothness metrics."""  # 中文释义：返回成功与平滑度的聚合指标。
        return {  # 返回字典
            "successes": int(successes),  # 成功数
            "attempts": int(attempts),  # 尝试数
            "steps": len(self.rows),  # 总步数
            "max_target_delta": _max(self.rows, "target_delta"),  # 最大目标增量
            "p95_target_delta": _percentile(self.rows, "target_delta", 0.95),  # 目标增量 95 分位
            "max_tcp_step": _max(self.rows, "tcp_step"),  # 最大 TCP 步长
            "p95_tcp_step": _percentile(self.rows, "tcp_step", 0.95),  # TCP 步长 95 分位
            "max_tcp_accel_step": _max(self.rows, "tcp_accel_step"),  # 最大 TCP 加速度
            "p95_tcp_accel_step": _percentile(self.rows, "tcp_accel_step", 0.95),  # TCP 加速度 95 分位
            "max_arm_delta": _max(self.rows, "arm_delta"),  # 最大机械臂增量
            "p95_arm_delta": _percentile(self.rows, "arm_delta", 0.95),  # 机械臂增量 95 分位
            "max_gripper_delta": _max(self.rows, "gripper_delta"),  # 最大夹爪增量
            "spike_count": _spike_count(self.rows),  # 尖峰数
        }  # 返回汇总字典


def parse_args() -> argparse.Namespace:  # 解析命令行参数
    """Parse command-line arguments for baseline benchmarking."""  # 中文释义：解析基线基准测试的命令行参数。
    parser = argparse.ArgumentParser(description=__doc__)  # 以模块文档作为说明
    parser.add_argument("--episodes", type=int, default=5)  # 回合数
    parser.add_argument("--out-dir", type=Path, default=None)  # 输出目录
    parser.add_argument("--control-hz", type=int, default=20)  # 控制频率
    parser.add_argument("--tasks", default="reach,lift,pick_place,push,stack")  # 任务列表
    parser.add_argument("--print-every", type=int, default=0)  # 打印间隔
    return parser.parse_args()  # 返回解析结果


def main() -> int:  # 基准测试主入口
    """Run selected baseline collectors and write trajectory summaries."""  # 中文释义：运行选定的基线采集器并写出轨迹汇总。
    args = parse_args()  # 解析参数
    out_dir = args.out_dir or Path(tempfile.gettempdir()) / (  # 确定输出目录
        f"dexsuite_baseline_trajectory_check_{time.strftime('%Y%m%d_%H%M%S')}"  # 格式化文本片段
    )  # 确定输出目录
    out_dir.mkdir(parents=True, exist_ok=True)  # 创建输出目录
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")  # 设置无头 OpenGL 平台

    summaries: dict[str, Any] = {"out_dir": str(out_dir), "tasks": {}}  # 初始化汇总
    for task in [part.strip() for part in args.tasks.split(",") if part.strip()]:  # 遍历任务
        print(f"task={task} starting episodes={args.episodes}")  # 打印开始
        if task == "reach":  # reach 任务
            summary = _run_reach(args, out_dir)  # 运行 reach 基准
        elif task in DIRECT_TASKS:  # 直接采集任务
            summary = _run_direct_task(task, DIRECT_TASKS[task], args, out_dir)  # 运行直接任务
        else:  # 未知任务
            raise ValueError(f"Unknown task {task!r}.")  # 抛出错误
        summaries["tasks"][task] = summary  # 记录任务汇总
        print(  # 打印信息
            f"task={task} successes={summary['successes']}/{summary['attempts']} "  # 格式化文本片段
            f"max_tcp_step={summary['max_tcp_step']:.4f} "  # 格式化文本片段
            f"p95_tcp_step={summary['p95_tcp_step']:.4f} "  # 格式化文本片段
            f"spikes={summary['spike_count']}",  # 格式化文本片段
        )  # 打印任务结果

    summary_path = out_dir / "summary.json"  # 汇总文件路径
    with summary_path.open("w") as f:  # 打开文件
        json.dump(summaries, f, indent=2, sort_keys=True)  # 写出 JSON
    print(f"summary={summary_path}")  # 打印路径
    return 0  # 返回成功


def _run_direct_task(  # 运行一个直接采集任务
    task: str,  # 任务名参数
    module: ModuleType,  # 模块参数
    bench_args: argparse.Namespace,  # 基准参数
    out_dir: Path,  # 输出目录参数
) -> dict[str, Any]:  # 返回汇总
    args = _module_default_args(module)  # 取模块默认参数
    args.episodes = 1  # 单回合
    args.max_attempts = 1  # 单次尝试
    args.no_record = True  # 关闭记录
    args.render_mode = "none"  # 不渲染
    args.cameras = "none"  # 无相机
    args.control_hz = int(bench_args.control_hz)  # 设置控制频率
    if int(bench_args.print_every) > 0:  # 指定打印间隔
        args.print_every = int(bench_args.print_every)  # 使用指定值
    else:  # 未指定
        args.print_every = 1_000_000  # 基本不打印

    env = lift._make_env(args)  # 创建环境
    recorder = StepRecorder(task, out_dir)  # 创建记录器
    original_step_target = module._step_target  # 备份原始单步函数
    module._step_target = recorder.wrap_step_target(original_step_target)  # 替换为记录包装
    try:  # 确保清理
        obs, _ = env.reset()  # 重置环境
        if env.horizon is not None and int(args.max_steps) > int(env.horizon):  # 步数超上限
            env.horizon = int(args.max_steps)  # 放宽上限
        slices = lift._action_slices(env)  # 动作切片
        low = torch.as_tensor(env.action_space.low, dtype=torch.float32, device=env.device)  # 动作下界
        high = torch.as_tensor(env.action_space.high, dtype=torch.float32, device=env.device)  # 动作上界

        successes = 0  # 成功数
        attempts = 0  # 尝试数
        for episode in range(int(bench_args.episodes)):  # 遍历回合
            if episode > 0:  # 非首回合
                obs, _ = env.reset()  # 重置环境
            recorder.reset_episode(episode)  # 清除该回合历史
            frame = lift.TcpToWristFrame.from_obs(obs, env.device)  # 坐标系变换
            success, obs, _ = _call_run_episode(  # 调用模块回合函数
                task,  # 任务名
                module,  # 参数：module
                env,  # 环境对象
                obs,  # 观测字典
                args,  # 命令行参数
                frame,  # 坐标系变换
                slices,  # 动作切片
                low,  # 动作下界
                high,  # 动作上界
                episode,  # 回合编号
            )  # 执行回合
            attempts += 1  # 尝试数加一
            successes += int(success)  # 累计成功

        csv_path = recorder.write_csv()  # 写出 CSV
        summary = recorder.summary(successes, attempts)  # 生成汇总
        summary["csv"] = str(csv_path)  # 记录 CSV 路径
        return summary  # 返回汇总
    finally:  # 无论成败
        module._step_target = original_step_target  # 恢复原始单步函数
        env.close()  # 关闭环境


def _call_run_episode(  # 调用模块的回合函数
    task: str,  # 任务名参数
    module: ModuleType,  # 模块参数
    env,  # 环境对象
    obs: dict,  # 观测字典参数
    args: argparse.Namespace,  # 命令行参数
    frame: lift.TcpToWristFrame,  # 坐标系变换参数
    slices,  # 动作切片
    low: torch.Tensor,  # 动作下界张量
    high: torch.Tensor,  # 动作上界张量
    episode: int,  # 回合编号参数
) -> tuple[bool, dict, int]:  # 返回成功标志、观测与保存数
    if task == "lift":  # lift 函数多一个 trace 参数
        return module._run_episode(env, obs, args, frame, slices, low, high, None, episode, None)  # 调用 lift 回合
    return module._run_episode(env, obs, args, frame, slices, low, high, None, episode)  # 调用其他任务回合


def _run_reach(bench_args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:  # 运行 reach 基准
    args = SimpleNamespace(  # 构造简单参数命名空间
        task="reach",  # 任务名
        manipulator="franka",  # 机械臂
        gripper="umi",  # 夹爪
        max_steps=180,  # 最大步数
        control_hz=int(bench_args.control_hz),  # 控制频率
        render_mode="none",  # 不渲染
        cameras="none",  # 无相机
        reach_steps=130,  # reach 段步数
        hold_steps=10,  # 保持段步数
        start_progress=0.02,  # 起始进度
        reach_tolerance=0.004,  # 到达容差
        no_record=True,  # 关闭记录
        save_all=False,  # 不保存全部
    )  # 构造简单参数命名空间
    env = lift._make_env(args)  # 创建环境
    recorder = StepRecorder("reach", out_dir)  # 创建记录器
    step_target = recorder.wrap_step_target(lift._step_target)  # 包装单步函数
    try:  # 确保清理
        obs, _ = env.reset()  # 重置环境
        if env.horizon is not None and int(args.max_steps) > int(env.horizon):  # 步数超上限
            env.horizon = int(args.max_steps)  # 放宽上限
        slices = lift._action_slices(env)  # 动作切片
        low = torch.as_tensor(env.action_space.low, dtype=torch.float32, device=env.device)  # 动作下界
        high = torch.as_tensor(env.action_space.high, dtype=torch.float32, device=env.device)  # 动作上界

        successes = 0  # 成功数
        attempts = 0  # 尝试数
        for episode in range(int(bench_args.episodes)):  # 遍历回合
            if episode > 0:  # 非首回合
                obs, _ = env.reset()  # 重置环境
            recorder.reset_episode(episode)  # 清除该回合历史
            frame = lift.TcpToWristFrame.from_obs(obs, env.device)  # 坐标系变换
            success, obs = _run_reach_episode(  # 运行 reach 回合
                env,  # 环境对象
                obs,  # 观测字典
                args,  # 命令行参数
                frame,  # 坐标系变换
                slices,  # 动作切片
                low,  # 动作下界
                high,  # 动作上界
                step_target,  # 单步目标函数
                episode,  # 回合编号
            )  # 执行回合
            attempts += 1  # 尝试数加一
            successes += int(success)  # 累计成功

        csv_path = recorder.write_csv()  # 写出 CSV
        summary = recorder.summary(successes, attempts)  # 生成汇总
        summary["csv"] = str(csv_path)  # 记录 CSV 路径
        return summary  # 返回汇总
    finally:  # 无论成败
        env.close()  # 关闭环境


def _run_reach_episode(  # 运行单个 reach 回合
    env,  # 环境对象
    obs: dict,  # 观测字典参数
    args: SimpleNamespace,  # 简单参数命名空间
    frame: lift.TcpToWristFrame,  # 坐标系变换参数
    slices,  # 动作切片
    low: torch.Tensor,  # 动作下界张量
    high: torch.Tensor,  # 动作上界张量
    step_target: Callable,  # 单步目标函数参数
    episode: int,  # 回合编号参数
) -> tuple[bool, dict]:  # 返回成功标志与观测
    start = lift._tcp_pos(obs, env.device).detach().clone()  # 起点
    goal = lift._object_pos(obs, "target_pos", env.device).detach().clone()  # 目标点
    success = False  # 成功标志
    step_idx = 0  # 步编号
    for i in range(int(args.reach_steps)):  # reach 段
        target = _smooth_line(start, goal, i, int(args.reach_steps), start_progress=float(args.start_progress))  # 平滑目标
        obs, success = step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            None,  # 空占位
            frame,  # 坐标系变换
            target,  # 目标位置
            grip_alpha=0.0,  # 夹爪全开
            trace=None,  # 无轨迹
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase="reach:target",  # 阶段
        )  # 执行一步
        step_idx += 1  # 步编号加一
        if success or float(torch.linalg.norm(lift._tcp_pos(obs, env.device) - goal)) <= float(args.reach_tolerance):  # 成功或到达容差
            return True, obs  # 返回成功

    for _ in range(int(args.hold_steps)):  # 保持段
        obs, success = step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            None,  # 空占位
            frame,  # 坐标系变换
            goal,  # 终点
            grip_alpha=0.0,  # 夹爪全开
            trace=None,  # 无轨迹
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase="reach:hold",  # 阶段
        )  # 执行一步
        step_idx += 1  # 步编号加一
        if success:  # 若成功
            return True, obs  # 返回成功
    return success, obs  # 返回最终状态


def _action_for_target(  # 根据目标构造动作
    env,  # 环境对象
    slices,  # 动作切片
    low: torch.Tensor,  # 动作下界张量
    high: torch.Tensor,  # 动作上界张量
    frame: lift.TcpToWristFrame,  # 坐标系变换参数
    tcp_target: torch.Tensor,  # TCP 目标参数
    grip_alpha: float,  # 夹爪开合值参数
) -> torch.Tensor:  # 返回动作张量
    action = torch.zeros(slices.total_dim, dtype=torch.float32, device=env.device)  # 初始化动作
    action[slices.arm] = lift._arm_action_for_tcp(frame, tcp_target)  # 机械臂动作
    action[slices.gripper] = lift._gripper_action(grip_alpha, slices.gripper, env.device)  # 夹爪动作
    return torch.minimum(torch.maximum(action, low), high).detach().clone()  # 裁剪并返回


def _module_default_args(module: ModuleType) -> argparse.Namespace:  # 获取模块默认参数
    with _temporary_argv([str(Path(module.__file__ or module.__name__))]):  # 临时替换命令行参数
        return module.parse_args()  # 解析默认参数


@contextmanager  # 上下文管理器装饰器
def _temporary_argv(argv: list[str]):  # 临时修改 sys.argv
    old = sys.argv[:]  # 备份原参数
    sys.argv = argv  # 替换参数
    try:  # 执行上下文
        yield  # 让出控制权
    finally:  # 结束时恢复
        sys.argv = old  # 恢复原参数


def _smooth_line(  # 计算平滑直线目标
    start: torch.Tensor,  # 起点参数
    goal: torch.Tensor,  # 终点参数
    step: int,  # 步序参数
    steps: int,  # 总步数参数
    *,  # 仅关键字参数分隔
    start_progress: float,  # 起始进度参数
) -> torch.Tensor:  # 返回目标张量
    denom = max(int(steps), 1)  # 总步数
    t = float(step + 1) / float(denom)  # 归一化进度
    start_u = max(0.0, min(float(start_progress), 0.25))  # 起始进度
    u = start_u + (1.0 - start_u) * lift._smoothstep(t)  # 平滑进度
    target = (1.0 - u) * start + u * goal  # 线性插值
    if step >= denom - 1:  # 末步
        target = goal.detach().clone()  # 精确落在终点
    return target.contiguous()  # 返回连续张量


def _delta_norm(value: torch.Tensor, prev: torch.Tensor | None) -> float:  # 计算增量范数
    if prev is None:  # 无上一步
        return 0.0  # 返回零
    n = min(value.numel(), prev.numel())  # 取较小长度
    return float(torch.linalg.norm(value.reshape(-1)[:n] - prev.reshape(-1)[:n]))  # 返回差值范数


def _add_vec(row: dict[str, Any], prefix: str, value: torch.Tensor) -> None:  # 记录向量分量
    for idx, item in enumerate(value.detach().cpu().reshape(-1)):  # 遍历每个分量
        row[f"{prefix}_{idx}"] = float(item)  # 写入带前缀的字段


def _csv_keys(rows: list[dict[str, Any]]) -> list[str]:  # 生成 CSV 列名
    preferred = [  # 首选列顺序
        "task",  # 任务
        "episode",  # 回合
        "step",  # 步
        "phase",  # 阶段
        "success",  # 成功
        "target_err",  # 目标误差
        "target_delta",  # 目标增量
        "tcp_step",  # TCP 步长
        "tcp_accel_step",  # TCP 加速度
        "action_delta",  # 动作增量
        "arm_delta",  # 机械臂增量
        "gripper_delta",  # 夹爪增量
        "grip_alpha",  # 夹爪值
    ]  # 首选列顺序
    keys = set()  # 所有字段集合
    for row in rows:  # 遍历记录行
        keys.update(row)  # 合并字段
    return [key for key in preferred if key in keys] + sorted(keys.difference(preferred))  # 首选在前其余排序


def _values(rows: list[dict[str, Any]], key: str) -> list[float]:  # 提取未成功行的指标值
    return [  # 返回列表
        float(row[key])  # 转为浮点
        for row in rows  # 遍历记录行
        if key in row and not bool(row.get("success", False))  # 排除成功行
    ]  # 返回数值列表


def _max(rows: list[dict[str, Any]], key: str) -> float:  # 求最大值
    values = _values(rows, key)  # 提取数值
    return max(values) if values else 0.0  # 空列表返回零


def _percentile(rows: list[dict[str, Any]], key: str, q: float) -> float:  # 求分位数
    values = sorted(_values(rows, key))  # 排序数值
    if not values:  # 空列表
        return 0.0  # 返回零
    idx = min(len(values) - 1, max(0, round(float(q) * (len(values) - 1))))  # 计算索引
    return values[idx]  # 返回分位值


def _spike_count(rows: list[dict[str, Any]]) -> int:  # 统计尖峰数
    count = 0  # 计数器
    for row in rows:  # 遍历记录行
        if bool(row.get("success", False)):  # 跳过成功行
            continue  # 继续下一行
        if (  # 条件判断
            float(row.get("tcp_step", 0.0)) > 0.040  # TCP 步长超阈值
            or float(row.get("tcp_accel_step", 0.0)) > 0.030  # TCP 加速度超阈值
            or float(row.get("arm_delta", 0.0)) > 0.080  # 机械臂增量超阈值
        ):  # 条件结束
            count += 1  # 计数加一
    return count  # 返回尖峰数


if __name__ == "__main__":  # 作为脚本直接执行
    raise SystemExit(main())  # 运行 main 并退出
