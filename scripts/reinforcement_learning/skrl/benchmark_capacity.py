"""Benchmark DexSuite SKRL vectorized env capacity."""  # 模块文档字符串：基准测试 DexSuite SKRL 向量化环境的容量

from __future__ import annotations  # 启用延迟求值的类型注解

import argparse  # 导入 argparse，用于解析命令行参数
import csv  # 导入 csv，用于写出结果表格
import json  # 导入 json，用于序列化结果
import resource  # 导入 resource，用于读取进程内存占用（仅 Linux/macOS）
import subprocess  # 导入 subprocess，用于启动子进程
import sys  # 导入 sys，用于修改模块搜索路径与获取解释器
import time  # 导入 time，用于计时
from pathlib import Path  # 导入 Path，用于处理文件路径
from typing import Any  # 导入 Any 类型，用于宽松的类型标注

import torch  # 导入 PyTorch 深度学习库

try:  # 尝试按包结构导入配置与环境构建函数
    from scripts.reinforcement_learning.skrl.configs import ENV_CONFIGS  # 从包绝对路径导入 ENV_CONFIGS
    from scripts.reinforcement_learning.skrl.envs import make_skrl_env  # 从包绝对路径导入 make_skrl_env
except ModuleNotFoundError as exc:  # 捕获模块未找到异常
    if exc.name not in {"scripts", "scripts.reinforcement_learning"}:  # 如果异常不是包路径导致的
        raise  # 重新抛出异常
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # 将本文件所在目录加入 sys.path
    from configs import ENV_CONFIGS  # 从同目录 configs 模块导入 ENV_CONFIGS
    from envs import make_skrl_env  # 从同目录 envs 模块导入 make_skrl_env


def _rss_mb() -> float:  # 定义读取进程最大常驻内存（MB）的函数
    """Return process max RSS in MB on Linux/macOS."""  # 函数文档字符串：返回进程在 Linux/macOS 上的最大常驻内存（MB）
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)  # 读取进程自身的最大常驻内存（单位因平台而异）
    if sys.platform == "darwin":  # 如果是 macOS
        rss /= 1024.0 * 1024.0  # macOS 单位为字节，除以 1024^2 得到 MB
    else:  # 否则（Linux）
        rss /= 1024.0  # Linux 单位为 KB，除以 1024 得到 MB
    return rss  # 返回内存占用（MB）


def _cuda_stats() -> dict[str, Any]:  # 定义采集 CUDA 显存统计的函数
    if not torch.cuda.is_available():  # 如果 CUDA 不可用
        return {  # 返回全空的 CUDA 统计
            "cuda_available": False,  # CUDA 不可用
            "cuda_allocated_mb": None,  # 已分配显存为 None
            "cuda_reserved_mb": None,  # 已保留显存为 None
            "cuda_free_mb": None,  # 空闲显存为 None
            "cuda_total_mb": None,  # 总显存为 None
        }
    free, total = torch.cuda.mem_get_info()  # 读取空闲与总显存（字节）
    return {  # 返回 CUDA 统计字典
        "cuda_available": True,  # CUDA 可用
        "cuda_allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 2),  # 已分配显存（MB）
        "cuda_reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 2),  # 已保留显存（MB）
        "cuda_free_mb": round(free / 1024**2, 2),  # 空闲显存（MB）
        "cuda_total_mb": round(total / 1024**2, 2),  # 总显存（MB）
    }


def _cube_positions(raw_env: Any) -> torch.Tensor | None:  # 定义读取立方体位置张量的函数
    cube = getattr(raw_env, "cube", None)  # 尝试获取原始环境的 cube 对象
    if cube is None or not hasattr(cube, "get_pos"):  # 如果 cube 不存在或没有 get_pos 方法
        return None  # 返回 None
    pos = cube.get_pos()  # 调用 get_pos 获取位置
    tensor = torch.as_tensor(pos, dtype=torch.float32).detach().cpu()  # 转为 CPU 上的 float32 张量并脱离计算图
    if tensor.ndim == 1:  # 如果是一维张量（单个位置）
        tensor = tensor.unsqueeze(0)  # 在第 0 维增加一维，变成 (1, D)
    return tensor  # 返回位置张量


def _randomization_stats(before: torch.Tensor | None, after: torch.Tensor | None) -> dict[str, Any]:  # 定义随机化统计函数
    if before is None:  # 如果没有重置前的位置数据
        return {  # 返回未检查随机化的统计
            "randomization_checked": False,  # 未检查
            "cube_xy_std": None,  # 立方体 xy 标准差为 None
            "reset_idx_cube_changed": None,  # 按索引重置后立方体是否变化为 None
        }

    xy = before[:, :2].reshape(before.shape[0], 2)  # 取所有立方体的 x、y 坐标，重塑为 (B, 2)
    cube_xy_std = float(torch.std(xy, dim=0).mean().item()) if xy.shape[0] > 1 else 0.0  # 计算 xy 标准差均值（单个时为 0）
    changed = None  # 初始化变化标志为 None
    if after is not None and before.shape == after.shape:  # 如果有重置后数据且形状一致
        delta = torch.linalg.norm(before - after, dim=-1)  # 计算每个立方体位置变化量的 L2 范数
        changed = bool(torch.any(delta > 1e-5).item())  # 若任一变化量超过阈值则判定已变化
    return {  # 返回随机化统计字典
        "randomization_checked": True,  # 已检查
        "cube_xy_std": round(cube_xy_std, 6),  # xy 标准差保留 6 位小数
        "reset_idx_cube_changed": changed,  # 记录按索引重置后立方体是否变化
    }


def run_single(args: argparse.Namespace) -> dict[str, Any]:  # 定义在独立进程中运行单个基准规模的函数
    """Run one benchmark size in a fresh process."""  # 函数文档字符串：在新进程中运行一个基准规模
    device_label = "cuda" if torch.cuda.is_available() else "cpu"  # 根据 CUDA 可用性选择设备标签
    result: dict[str, Any] = {  # 初始化结果字典
        "env": args.env,  # 环境名
        "robot_preset": args.robot_preset or ENV_CONFIGS[args.env].default_robot_preset,  # 机器人预设（缺省用默认值）
        "n_envs": args.n_envs,  # 并行环境数
        "steps": args.steps,  # 步数
        "device": device_label,  # 设备标签
        "ok": False,  # 初始标记为未成功
    }
    t0 = time.perf_counter()  # 记录起始时间戳
    env = None  # 初始化环境为 None
    try:  # 开始基准测试
        env = make_skrl_env(  # 构建并包装环境
            args.env,  # 环境名
            n_envs=args.n_envs,  # 并行环境数
            render_mode=None,  # 不渲染
            robot_preset=args.robot_preset,  # 机器人预设
        )
        build_s = time.perf_counter() - t0  # 计算环境构建耗时

        reset_t0 = time.perf_counter()  # 记录重置起始时间
        obs, _info = env.reset()  # 重置环境，得到观测
        reset_s = time.perf_counter() - reset_t0  # 计算重置耗时
        before_cube = _cube_positions(env._env)  # noqa: SLF001  # 读取重置后的立方体位置（访问私有属性，忽略警告）

        action_dim = int(env.action_space.shape[-1])  # 取动作空间最后一维作为动作维度
        step_t0 = time.perf_counter()  # 记录步进起始时间
        for _ in range(args.steps):  # 循环执行指定步数
            actions = torch.empty(  # 创建空的动作张量
                (args.n_envs, action_dim),  # 形状为 (并行环境数, 动作维度)
                device=env.device,  # 使用环境设备
                dtype=torch.float32,  # float32 类型
            ).uniform_(-0.25, 0.25)  # 用 [-0.25, 0.25] 均匀分布填充
            obs, reward, terminated, truncated, _info = env.step(actions)  # 执行一步环境交互
        step_total_s = time.perf_counter() - step_t0  # 计算步进总耗时

        reset_idx_s = None  # 初始化按索引重置耗时为 None
        after_cube = None  # 初始化按索引重置后立方体位置为 None
        if args.n_envs > 1:  # 仅当并行环境数大于 1 时测试按索引重置
            idx = torch.unique(  # 构造并去重的索引张量
                torch.tensor(  # 创建张量
                    [0, args.n_envs // 2, args.n_envs - 1],  # 取首、中、尾三个环境索引
                    dtype=torch.long,  # 长整型
                ),
            )
            reset_idx_t0 = time.perf_counter()  # 记录按索引重置起始时间
            reset_obs, _reset_info = env.reset_by_idx(idx)  # 按索引重置
            reset_idx_s = time.perf_counter() - reset_idx_t0  # 计算按索引重置耗时
            if reset_obs.shape[0] not in {args.n_envs, int(idx.numel())}:  # 若返回行数既不是全部也不是索引数量
                raise RuntimeError(  # 抛出运行时异常
                    f"reset_by_idx returned unexpected shape {tuple(reset_obs.shape)}",  # 错误信息包含实际形状
                )
            after_cube = _cube_positions(env._env)  # noqa: SLF001  # 读取按索引重置后的立方体位置

        result.update(  # 更新结果字典
            {
                "ok": True,  # 标记成功
                "obs_shape": list(obs.shape),  # 观测形状
                "reward_shape": list(reward.shape),  # 奖励形状
                "terminated_shape": list(terminated.shape),  # 终止标志形状
                "truncated_shape": list(truncated.shape),  # 截断标志形状
                "build_s": round(build_s, 4),  # 环境构建耗时
                "reset_s": round(reset_s, 4),  # 重置耗时
                "step_total_s": round(step_total_s, 4),  # 步进总耗时
                "step_s": round(step_total_s / max(args.steps, 1), 4),  # 平均每步耗时
                "reset_idx_s": None if reset_idx_s is None else round(reset_idx_s, 4),  # 按索引重置耗时
                "rss_mb": round(_rss_mb(), 2),  # 当前内存占用
            },
        )
        result.update(_cuda_stats())  # 合并 CUDA 统计
        result.update(_randomization_stats(before_cube, after_cube))  # 合并随机化统计
        return result  # 返回结果字典
    except Exception as exc:  # noqa: BLE001  # 捕获任意异常
        result.update(  # 更新失败信息
            {
                "ok": False,  # 标记失败
                "error": f"{type(exc).__name__}: {exc}",  # 错误信息：异常类型与内容
                "elapsed_s": round(time.perf_counter() - t0, 4),  # 已用时间
                "rss_mb": round(_rss_mb(), 2),  # 当前内存占用
            },
        )
        result.update(_cuda_stats())  # 合并 CUDA 统计
        return result  # 返回结果字典
    finally:  # 无论成功失败都执行
        if env is not None:  # 如果环境已创建
            env.close()  # 关闭环境


def _powers(max_envs: int, min_envs: int = 1) -> list[int]:  # 定义生成 2 的幂次列表的函数
    values = []  # 初始化结果列表
    n = 1  # 从 1 开始
    while n <= max_envs:  # 只要不超过最大值
        if n >= min_envs:  # 且不小于最小值
            values.append(n)  # 加入列表
        n *= 2  # 翻倍
    return values  # 返回幂次列表


def run_sweep(args: argparse.Namespace) -> list[dict[str, Any]]:  # 定义遍历各并行规模逐一子进程测试的函数
    """Run one subprocess per vectorization size."""  # 函数文档字符串：每个向量化规模启动一个子进程测试
    results = []  # 初始化结果列表
    script = Path(__file__).resolve()  # 取本脚本的绝对路径
    for n_envs in _powers(args.max_envs, args.min_envs):  # 遍历每个 2 的幂次规模
        cmd = [  # 构造子进程命令
            sys.executable,  # Python 解释器
            str(script),  # 本脚本路径
            "--single",  # 单次模式标志
            "--env",  # 环境参数
            args.env,  # 环境名
            "--n-envs",  # 并行环境数参数
            str(n_envs),  # 规模值
            "--steps",  # 步数参数
            str(args.steps),  # 步数值
        ]
        if args.robot_preset is not None:  # 如果指定了机器人预设
            cmd += ["--robot-preset", args.robot_preset]  # 追加机器人预设参数
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)  # 运行子进程并捕获输出
        lines = [line for line in proc.stdout.splitlines() if line.strip()]  # 过滤出非空输出行
        try:  # 尝试解析最后一行 JSON
            result = json.loads(lines[-1])  # 解析最后一行为结果字典
        except (IndexError, json.JSONDecodeError):  # 解析失败
            result = {  # 构造失败结果
                "env": args.env,  # 环境名
                "robot_preset": args.robot_preset or ENV_CONFIGS[args.env].default_robot_preset,  # 机器人预设
                "n_envs": n_envs,  # 并行环境数
                "steps": args.steps,  # 步数
                "ok": False,  # 标记失败
                "error": proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}",  # 错误信息取自错误/标准输出或退出码
            }
        results.append(result)  # 将结果加入列表
        print(_format_row(result), flush=True)  # 打印该行结果
        if args.stop_on_fail and not result.get("ok", False):  # 如果配置了失败即停止且本次失败
            break  # 终止遍历
    if args.output:  # 如果指定了输出文件
        _write_csv(Path(args.output), results)  # 写出 CSV 结果
    return results  # 返回结果列表


def _format_row(row: dict[str, Any]) -> str:  # 定义格式化单行结果的函数
    if not row.get("ok", False):  # 如果该行失败
        return f"{row.get('n_envs'):>5} FAIL {row.get('error')}"  # 返回右对齐规模与失败信息
    return (  # 返回成功行信息（多行字符串拼接）
        f"{row['n_envs']:>5} ok "  # 规模与 ok 标志
        f"reset={row['reset_s']:.3f}s "  # 重置耗时
        f"step={row['step_s']:.3f}s "  # 每步耗时
        f"rss={row['rss_mb']:.1f}MB "  # 内存占用
        f"cuda={row.get('cuda_available')} "  # CUDA 是否可用
        f"xy_std={row.get('cube_xy_std')}"  # 立方体 xy 标准差
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:  # 定义写出 CSV 的函数
    path.parent.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在
    keys = sorted({key for row in rows for key in row})  # 收集所有行的键并排序作为表头
    with path.open("w", newline="", encoding="utf-8") as f:  # 以 UTF-8 编码打开文件
        writer = csv.DictWriter(f, fieldnames=keys)  # 用表头创建字典写入器
        writer.writeheader()  # 写表头
        writer.writerows(rows)  # 写所有数据行


def build_parser() -> argparse.ArgumentParser:  # 定义构建命令行解析器的函数
    parser = argparse.ArgumentParser(description=__doc__)  # 创建解析器并使用模块文档字符串作描述
    parser.add_argument("--env", default="lift", choices=sorted(ENV_CONFIGS))  # 添加 --env 参数，默认 lift
    parser.add_argument("--robot-preset", default=None)  # 添加 --robot-preset 参数
    parser.add_argument("--min-envs", type=int, default=1)  # 添加 --min-envs 参数，默认 1
    parser.add_argument("--max-envs", type=int, default=2048)  # 添加 --max-envs 参数，默认 2048
    parser.add_argument("--n-envs", type=int, default=1)  # 添加 --n-envs 参数，默认 1
    parser.add_argument("--steps", type=int, default=2)  # 添加 --steps 参数，默认 2
    parser.add_argument("--output", default="/tmp/dexsuite_skrl_capacity.csv")  # 添加 --output 参数，默认输出路径
    parser.add_argument("--single", action="store_true")  # 添加 --single 开关参数
    parser.add_argument("--stop-on-fail", action=argparse.BooleanOptionalAction, default=True)  # 添加 --stop-on-fail 布尔开关，默认 True
    return parser  # 返回解析器


def main() -> None:  # 定义主函数
    args = build_parser().parse_args()  # 解析命令行参数
    if args.single:  # 如果是单次模式
        print(json.dumps(run_single(args), sort_keys=True))  # 运行单个规模并打印排序后的 JSON
    else:  # 否则
        run_sweep(args)  # 运行规模扫描


if __name__ == "__main__":  # 仅在作为主程序执行时进入
    main()  # 调用主函数
