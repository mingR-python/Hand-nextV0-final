"""Launch DexSuite robomimic auto trainings until rollout success is high enough.

This is intentionally a thin orchestration script around ``train.py``. It keeps
the training command visible, watches the robomimic log file for rollout
``Success_Rate``, and stops a run once it reaches the requested threshold.
"""

from __future__ import annotations  # 启用延迟求值的注解

import argparse  # 命令行参数解析
import json  # JSON 序列化
import os  # 操作系统接口（进程组信号）
import re  # 正则表达式
import signal  # 信号常量
import subprocess  # 子进程管理
import sys  # 系统相关（标准错误输出）
import time  # 时间工具
from dataclasses import dataclass  # 数据类装饰器
from pathlib import Path  # 文件路径操作
from typing import Any  # 任意类型

DEFAULT_PYTHON = "/usr/local/data/anas/miniconda3/envs/robomimic_venv/bin/python"  # 默认训练用 Python 解释器路径
DEFAULT_OUTPUT_DIR = "../bc_trained_models"  # 默认模型输出目录
SUCCESS_PATTERN = re.compile(r'"Success_Rate"\s*:\s*([-+0-9.eE]+)')  # 匹配日志中 Success_Rate 数值的正则


@dataclass(frozen=True)  # 不可变数据类
class AutoDataset:  # 调用训练封装所需的数据集元信息
    """Dataset metadata needed to invoke the training wrapper."""

    dataset_name: str  # 数据集名称
    repo_id: str  # 数据仓库标识
    task: str  # 任务名称
    h5_basename: str  # HDF5 文件基名


@dataclass
class _MonitorState:  # 监控运行状态
    latest_success: float | None = None  # 最近一次成功率
    best_success: float | None = None  # 历史最佳成功率
    threshold_hit_at: float | None = None  # 首次达到阈值的单调时间戳


AUTO_DATASETS: dict[str, AutoDataset] = {  # 预置的自动训练数据集注册表
    "reach_auto": AutoDataset(  # 到达任务数据集
        dataset_name="reach_auto",  # 数据集名
        repo_id="collected_dataset/reach/reach_260622_034435",  # 数据仓库标识
        task="reach",  # 任务名
        h5_basename="reach_auto",  # HDF5 基名
    ),
    "stack_auto": AutoDataset(  # 堆叠任务数据集
        dataset_name="stack_auto",  # 数据集名
        repo_id="collected_dataset/stack/stack_260622_035837",  # 数据仓库标识
        task="stack",  # 任务名
        h5_basename="stack_auto",  # HDF5 基名
    ),
    "pick_and_place_auto": AutoDataset(  # 抓取放置任务数据集
        dataset_name="pick_and_place_auto",  # 数据集名
        repo_id="collected_dataset/pick_place/pick_place_260622_053759",  # 数据仓库标识
        task="pick_place",  # 任务名
        h5_basename="pick_and_place_auto",  # HDF5 基名
    ),
    "push_auto": AutoDataset(  # 推动任务数据集
        dataset_name="push_auto",  # 数据集名
        repo_id="collected_dataset/push/push_260622_055500",  # 数据仓库标识
        task="push",  # 任务名
        h5_basename="push_auto",  # HDF5 基名
    ),
}


def _repo_root() -> Path:  # 计算仓库根目录
    return Path(__file__).resolve().parents[3]  # 本文件向上三级即仓库根


def _output_root(output_dir: str | Path) -> Path:  # 解析输出根目录为绝对路径
    path = Path(output_dir).expanduser()  # 展开用户目录
    if path.is_absolute():  # 已是绝对路径
        return path  # 直接返回
    return (_repo_root() / path).resolve()  # 相对路径基于仓库根解析


def _run_dirs(output_dir: Path, run_name: str) -> list[Path]:  # 列出某次运行名下的所有子目录
    root = output_dir / run_name  # 运行根目录
    if not root.is_dir():  # 目录不存在
        return []  # 返回空列表
    return sorted(path for path in root.iterdir() if path.is_dir())  # 排序返回子目录


def _latest_run_dir(output_dir: Path, run_name: str) -> Path | None:  # 取最新的运行目录
    run_dirs = _run_dirs(output_dir, run_name)  # 所有运行目录
    return run_dirs[-1] if run_dirs else None  # 有则返回最后一个，否则 None


def _success_rates(log_path: Path, start_offset: int = 0) -> list[float]:  # 从日志提取所有成功率
    if not log_path.is_file():  # 日志不存在
        return []  # 返回空列表
    try:  # 尝试读取日志
        text = log_path.read_text(errors="ignore")  # 读取文本并忽略解码错误
    except OSError:  # 读取失败
        return []  # 返回空列表
    if start_offset > 0:  # 需要从某偏移开始
        text = text[start_offset:]  # 截取偏移后的文本
    return [float(match) for match in SUCCESS_PATTERN.findall(text)]  # 匹配全部成功率并转浮点


def _latest_success_rate(log_path: Path, start_offset: int = 0) -> float | None:  # 取最近一次成功率
    rates = _success_rates(log_path, start_offset=start_offset)  # 所有成功率
    return rates[-1] if rates else None  # 有则返回最后一个


def _best_success_rate(log_path: Path, start_offset: int = 0) -> float | None:  # 取历史最佳成功率
    rates = _success_rates(log_path, start_offset=start_offset)  # 所有成功率
    return max(rates) if rates else None  # 有则返回最大值


def _build_train_command(dataset: AutoDataset, args: argparse.Namespace) -> list[str]:  # 构造训练命令行
    run_name = args.name_template.format(dataset=dataset.dataset_name)  # 按模板生成运行名
    cmd = [  # 命令参数列表
        args.python,  # Python 解释器
        "-m",  # 以模块方式运行
        "scripts.imitation_learning.robomimic.train",  # 训练模块
        "--dataset-name",  # 数据集名参数
        dataset.dataset_name,  # 数据集名
        "--repo-id",  # 仓库标识参数
        dataset.repo_id,  # 仓库标识
        "--task",  # 任务参数
        dataset.task,  # 任务名
        "--h5-basename",  # HDF5 基名参数
        dataset.h5_basename,  # HDF5 基名
        "--config",  # 配置类型参数
        "bc",  # 行为克隆配置
        "--sensors",  # 传感器参数
        "state",  # 使用状态观测
        "--architecture",  # 网络架构参数
        "mlp",  # 多层感知机
        "--rollout",  # 展开（rollout）配置参数
        "standard",  # 标准展开
        "--name",  # 运行名参数
        run_name,  # 运行名
        "--output-dir",  # 输出目录参数
        args.output_dir,  # 输出目录
        "--num-epochs",  # 训练轮数参数
        str(args.num_epochs),  # 轮数
        "--batch-size",  # 批大小参数
        str(args.batch_size),  # 批大小
        "--epoch-every-n-steps",  # 每隔多少步记一次 epoch 参数
        str(args.epoch_every_n_steps),  # 间隔步数
        "--validation-epoch-every-n-steps",  # 验证 epoch 间隔参数
        str(args.validation_epoch_every_n_steps),  # 验证间隔
        "--hdf5-normalize-obs",  # 对观测做归一化
        "--train-dataset-keys",  # 指定常用数据集键
        "actions",  # 动作键
        "rewards",  # 奖励键
        "dones",  # 结束标志键
        "--lr",  # 学习率参数
        str(args.lr),  # 学习率
        "--bc-gaussian",  # 使用高斯策略的 BC
        "--save-models",  # 保存模型
        "--render-video",  # 渲染视频
        "--video-skip",  # 视频跳帧参数
        str(args.video_skip),  # 跳帧数
        "--rollout-enabled",  # 启用 rollout 评估
        "--rollout-n",  # rollout 次数参数
        str(args.rollout_n),  # rollout 次数
        "--rollout-horizon",  # rollout 步数上限参数
        str(args.rollout_horizon),  # 步数上限
        "--rollout-rate",  # rollout 频率参数
        str(args.rollout_rate),  # 频率
        "--rollout-warmstart",  # rollout 预热步数参数
        str(args.rollout_warmstart),  # 预热步数
        "--rollout-terminate-on-success",  # 成功即终止 rollout
    ]
    if args.force_convert:  # 若要求强制重新转换
        cmd.append("--force-convert")  # 追加参数
    return cmd  # 返回命令


def _terminate_process_group(process: subprocess.Popen[Any], timeout: float) -> None:  # 优雅终止整个进程组
    if process.poll() is not None:  # 进程已退出
        return  # 直接返回
    try:  # 先发送 SIGINT
        os.killpg(process.pid, signal.SIGINT)  # 向进程组发送中断信号
    except ProcessLookupError:  # 进程不存在
        return  # 返回
    try:  # 等待进程退出
        process.wait(timeout=timeout)  # 最多等待 timeout 秒
    except subprocess.TimeoutExpired:  # 超时未退出
        pass  # 继续下一级信号
    else:  # 正常退出
        return  # 返回

    try:  # 发送 SIGTERM
        os.killpg(process.pid, signal.SIGTERM)  # 向进程组发送终止信号
    except ProcessLookupError:  # 进程不存在
        return  # 返回
    try:  # 再次等待
        process.wait(timeout=timeout)  # 最多等待 timeout 秒
    except subprocess.TimeoutExpired:  # 仍超时
        pass  # 继续强制杀死
    else:  # 正常退出
        return  # 返回

    try:  # 最后发送 SIGKILL
        os.killpg(process.pid, signal.SIGKILL)  # 强制杀死进程组
    except ProcessLookupError:  # 进程不存在
        return  # 返回
    process.wait()  # 等待强制终止完成


def _write_summary(summary_path: Path, rows: list[dict[str, Any]]) -> None:  # 写出汇总 JSON
    summary_path.parent.mkdir(parents=True, exist_ok=True)  # 确保父目录存在
    summary_path.write_text(json.dumps(rows, indent=2) + "\n")  # 缩进 2 写出并补换行


def _new_run_dir(  # 查找本次新出现的运行目录
    output_root: Path,  # 输出根目录
    run_name: str,  # 运行名
    previous_run_dirs: set[Path],  # 启动前已存在的运行目录集合
) -> Path | None:  # 返回新目录或 None
    candidates = [  # 过滤出新增目录
        path for path in _run_dirs(output_root, run_name) if path not in previous_run_dirs  # 排除旧目录
    ]
    return candidates[-1] if candidates else None  # 有则返回最新，否则 None


def _update_monitor_state(  # 更新监控状态
    dataset: AutoDataset,  # 当前数据集
    run_dir: Path,  # 运行目录
    args: argparse.Namespace,  # 命令行参数
    state: _MonitorState,  # 监控状态
) -> None:  # 无返回值
    log_path = run_dir / "logs" / "log.txt"  # 日志文件路径
    success = _latest_success_rate(log_path)  # 最近成功率
    current_best_success = _best_success_rate(log_path)  # 当前最佳成功率
    if current_best_success is not None:  # 若已知最佳
        state.best_success = current_best_success  # 更新最佳值

    if success is not None and success != state.latest_success:  # 成功率有变化
        state.latest_success = success  # 记录最新值
        print(  # 打印进度
            "[auto-train] "  # 前缀
            f"{dataset.dataset_name} latest Success_Rate={success:.3f}, "  # 数据集与最新成功率
            f"best={state.best_success:.3f}",  # 最佳成功率
            flush=True,  # 立即刷新
        )

    if (  # 首次达到阈值
        state.best_success is not None  # 已知最佳
        and state.best_success >= args.threshold  # 达到阈值
        and state.threshold_hit_at is None  # 尚未记录
    ):
        state.threshold_hit_at = time.monotonic()  # 记录达到阈值的时间
        print(  # 打印提示
            "[auto-train] threshold reached; waiting "  # 已达标，等待
            f"{args.stop_delay_seconds:.1f}s before stopping",  # 延迟秒数
            flush=True,  # 立即刷新
        )


def _should_stop_for_threshold(args: argparse.Namespace, state: _MonitorState) -> bool:  # 判断是否应因达标而停止
    return (  # 返回判断结果
        state.threshold_hit_at is not None  # 已记录达标时间
        and time.monotonic() - state.threshold_hit_at >= args.stop_delay_seconds  # 已等待足够延迟
    )


def _run_one(dataset: AutoDataset, args: argparse.Namespace) -> dict[str, Any]:  # 运行单个数据集的训练
    output_root = _output_root(args.output_dir)  # 输出根目录
    run_name = args.name_template.format(dataset=dataset.dataset_name)  # 运行名
    cmd = _build_train_command(dataset, args)  # 训练命令
    previous_run_dirs = set(_run_dirs(output_root, run_name))  # 记录启动前已有目录

    print("\n" + "=" * 100, flush=True)  # 打印分隔线
    print(f"[auto-train] starting {dataset.dataset_name}", flush=True)  # 打印开始信息
    print("[auto-train] command:", " ".join(cmd), flush=True)  # 打印完整命令

    process = subprocess.Popen(  # noqa: S603  # 启动训练子进程
        cmd,  # 命令
        cwd=_repo_root(),  # 工作目录为仓库根
        start_new_session=True,  # 新会话，便于按进程组终止
    )

    run_dir: Path | None = None  # 运行目录初始未知
    monitor_state = _MonitorState()  # 初始化监控状态

    try:  # 监控循环
        while process.poll() is None:  # 进程仍在运行
            if run_dir is None:  # 尚未定位运行目录
                run_dir = _new_run_dir(output_root, run_name, previous_run_dirs)  # 查找新目录
                if run_dir is not None:  # 找到新目录
                    print(f"[auto-train] run dir: {run_dir}", flush=True)  # 打印目录

            if run_dir is not None:  # 已定位目录
                _update_monitor_state(dataset, run_dir, args, monitor_state)  # 更新监控
                if _should_stop_for_threshold(args, monitor_state):  # 达标且延迟已过
                    _terminate_process_group(process, timeout=args.stop_timeout_seconds)  # 终止进程组
                    break  # 退出监控循环

            time.sleep(args.poll_seconds)  # 等待下一次轮询
    except KeyboardInterrupt:  # 用户中断
        print("[auto-train] interrupted; stopping active training process", flush=True)  # 打印提示
        _terminate_process_group(process, timeout=args.stop_timeout_seconds)  # 终止进程组
        raise  # 重新抛出中断

    return_code = process.wait()  # 等待进程结束并获取返回码
    if run_dir is None:  # 仍未知运行目录
        run_dir = _latest_run_dir(output_root, run_name)  # 回退到最新目录
    best_success = (  # 读取最佳成功率
        _best_success_rate(run_dir / "logs" / "log.txt") if run_dir is not None else None  # 有目录则读日志
    )
    reached = best_success is not None and best_success >= args.threshold  # 是否达到阈值
    result = {  # 组装结果字典
        "dataset": dataset.dataset_name,  # 数据集名
        "task": dataset.task,  # 任务名
        "run_name": run_name,  # 运行名
        "run_dir": str(run_dir) if run_dir is not None else None,  # 运行目录
        "best_success_rate": best_success,  # 最佳成功率
        "threshold": args.threshold,  # 阈值
        "threshold_reached": reached,  # 是否达标
        "return_code": return_code,  # 进程返回码
    }
    print(f"[auto-train] result: {json.dumps(result, indent=2)}", flush=True)  # 打印结果
    return result  # 返回结果


def parse_args() -> argparse.Namespace:  # 解析命令行参数
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(  # 创建参数解析器
        description=(  # 描述文本
            "Train auto low-dimensional BC-Gaussian policies and stop each run "  # 训练低维 BC 高斯策略
            "once rollout success reaches the threshold."  # 达到阈值即停止
        )
    )
    parser.add_argument(  # 任务列表参数
        "--tasks",  # 参数名
        nargs="+",  # 接受一个或多个值
        choices=sorted(AUTO_DATASETS),  # 只允许已注册数据集
        default=list(AUTO_DATASETS),  # 默认全部
    )
    parser.add_argument("--threshold", type=float, default=0.8)  # 成功率阈值，默认 0.8
    parser.add_argument("--python", default=DEFAULT_PYTHON)  # 训练用 Python 解释器
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)  # 输出目录
    parser.add_argument(  # 运行名模板参数
        "--name-template",  # 参数名
        default="{dataset}_bc_lowdim_gaussian",  # 默认模板
        help="Python format string with {dataset}.",  # 帮助文本
    )
    parser.add_argument("--num-epochs", type=int, default=1000)  # 训练轮数
    parser.add_argument("--batch-size", type=int, default=100)  # 批大小
    parser.add_argument("--epoch-every-n-steps", type=int, default=100)  # 记录 epoch 的步间隔
    parser.add_argument("--validation-epoch-every-n-steps", type=int, default=10)  # 验证 epoch 间隔
    parser.add_argument("--lr", type=float, default=1e-4)  # 学习率
    parser.add_argument("--video-skip", type=int, default=5)  # 视频跳帧数
    parser.add_argument("--rollout-n", type=int, default=5)  # rollout 次数
    parser.add_argument("--rollout-horizon", type=int, default=400)  # rollout 步数上限
    parser.add_argument("--rollout-rate", type=int, default=100)  # rollout 频率
    parser.add_argument("--rollout-warmstart", type=int, default=0)  # rollout 预热步数
    parser.add_argument("--poll-seconds", type=float, default=10.0)  # 轮询间隔秒数
    parser.add_argument(  # 达标后停止延迟参数
        "--stop-delay-seconds",  # 参数名
        type=float,  # 浮点类型
        default=45.0,  # 默认 45 秒
        help="Delay after threshold hit so robomimic can finish checkpoint writes.",  # 帮助文本
    )
    parser.add_argument("--stop-timeout-seconds", type=float, default=60.0)  # 终止进程的超时秒数
    parser.add_argument(  # 强制重新转换参数
        "--force-convert",  # 参数名
        action="store_true",  # 作为布尔开关
        help="Regenerate HDF5 before training each dataset.",  # 帮助文本
    )
    parser.add_argument(  # 汇总 JSON 路径参数
        "--summary-json",  # 参数名
        default="runs/imitation_learning/robomimic/auto_train_summary.json",  # 默认路径
    )
    return parser.parse_args()  # 解析并返回


def main() -> int:  # 主入口
    """Run all requested training jobs."""
    args = parse_args()  # 解析参数
    results: list[dict[str, Any]] = []  # 结果列表
    for task_name in args.tasks:  # 逐个任务训练
        result = _run_one(AUTO_DATASETS[task_name], args)  # 运行单个任务
        results.append(result)  # 收集结果
        _write_summary(_repo_root() / args.summary_json, results)  # 写汇总文件
        if result["return_code"] != 0 and not result["threshold_reached"]:  # 未达标且异常退出
            print(  # 打印错误
                f"[auto-train] {task_name} exited before reaching threshold; stopping batch.",  # 提示停止批量
                file=sys.stderr,  # 输出到标准错误
                flush=True,  # 立即刷新
            )
            return int(result["return_code"] or 1)  # 返回非零退出码

    print("\n[auto-train] complete", flush=True)  # 打印完成
    print(json.dumps(results, indent=2), flush=True)  # 打印全部结果
    return 0  # 成功退出码


if __name__ == "__main__":  # 作为脚本运行
    raise SystemExit(main())  # 执行主入口并以返回值作为退出码
