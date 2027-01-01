"""CLI for the DexSuite interactive builder."""  # 模块文档字符串：DexSuite 交互式构建器的命令行接口

from __future__ import annotations  # 启用延迟求值的类型注解

import argparse  # 导入 argparse，用于解析命令行参数
import sys  # 导入 sys，用于读取命令行参数
from collections.abc import Sequence  # 导入 Sequence 抽象基类，用于类型标注
from pathlib import Path  # 导入 Path，用于处理文件路径

if __package__:  # 如果以包形式运行
    from scripts.interactive_builder.spec import BuilderSpec  # 从包绝对路径导入 BuilderSpec
else:  # 否则直接运行脚本
    from spec import BuilderSpec  # 从同目录 spec 模块导入 BuilderSpec


def _default_ui() -> str:  # 定义返回默认 UI 模式的函数
    try:  # 尝试导入 curses
        __import__("curses")  # 动态导入 curses 模块
    except ImportError:  # 如果 curses 不可用
        return "simple"  # 返回 simple 模式
    else:  # 否则
        return "tui"  # 返回 tui 模式


def _add_build_args(p: argparse.ArgumentParser) -> None:  # 定义添加 build 子命令参数的函数
    p.add_argument(  # 添加 --ui 参数
        "--ui",  # 参数名
        choices=("tui", "simple"),  # 可选值
        default=_default_ui(),  # 默认值按 curses 可用性决定
        help="User interface mode (default: tui if available).",  # 帮助说明：用户界面模式
    )
    p.add_argument(  # 添加 --output 参数
        "--output",  # 参数名
        type=Path,  # 类型为 Path
        default=Path("dexsuite_builder_spec.json"),  # 默认输出文件名
        help="Where to write the saved builder spec (JSON).",  # 帮助说明：保存 builder 规格的 JSON 文件路径
    )
    p.add_argument(  # 添加 --no-run 参数
        "--no-run",  # 参数名
        action="store_true",  # 出现即置 True
        help="Only build + save; do not launch the environment runner.",  # 帮助说明：只构建并保存，不启动环境运行器
    )
    p.add_argument(  # 添加 --input 参数
        "--input",  # 参数名
        dest="input_device",  # 存到 input_device 属性
        choices=("keyboard", "spacemouse", "vive_controller", "vive_tracker", "none"),  # 可选遥操作设备
        default=None,  # 默认 None
        help=(  # 帮助说明（多行拼接）
            "Override the teleoperation input device when auto-running after build "  # 覆盖构建后自动运行时使用的遥操作设备
            "(default: use the builder selection)."  # 默认使用构建器中的选择
        ),
    )


def _add_run_args(p: argparse.ArgumentParser) -> None:  # 定义添加 run 子命令参数的函数
    p.add_argument(  # 添加 --config 参数
        "--config",  # 参数名
        type=Path,  # 类型为 Path
        required=True,  # 必填
        help="Path to a builder spec JSON file created by the builder.",  # 帮助说明：由构建器创建的 builder 规格 JSON 文件路径
    )
    p.add_argument(  # 添加 --input 参数
        "--input",  # 参数名
        dest="input_device",  # 存到 input_device 属性
        choices=("keyboard", "spacemouse", "vive_controller", "vive_tracker", "none"),  # 可选遥操作设备
        default=None,  # 默认 None
        help="Override the teleoperation input device from the saved spec.",  # 帮助说明：覆盖保存规格中的遥操作设备
    )


def _cmd_build(args: argparse.Namespace) -> int:  # 定义 build 子命令处理函数
    if args.ui == "tui":  # 如果 UI 模式为 tui
        if __package__:  # 如果以包形式运行
            from scripts.interactive_builder.tui import run_tui  # 从包绝对路径导入 run_tui
        else:  # 否则
            from tui import run_tui  # 从同目录 tui 模块导入 run_tui

        spec = run_tui()  # 运行 TUI 构建器得到规格
    else:  # 否则使用 simple 模式
        if __package__:  # 如果以包形式运行
            from scripts.interactive_builder.simple import run_simple_builder  # 从包绝对路径导入 run_simple_builder
        else:  # 否则
            from simple import run_simple_builder  # 从同目录 simple 模块导入 run_simple_builder

        spec = run_simple_builder()  # 运行简单构建器得到规格

    args.output.parent.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在
    spec.to_json(args.output)  # 把规格写到 JSON 文件
    print(f"[dexsuite-builder] wrote spec -> {args.output}")  # 打印已写规格的提示

    if args.no_run:  # 如果指定只构建不运行
        return 0  # 直接返回成功退出码 0

    if __package__:  # 如果以包形式运行
        from scripts.interactive_builder.runner import run_from_spec  # 从包绝对路径导入 run_from_spec
    else:  # 否则
        from runner import run_from_spec  # 从同目录 runner 模块导入 run_from_spec

    # CLI flag wins only when explicitly provided; otherwise keep the TUI/simple  # 注释：仅当显式提供时 CLI 标志才生效；否则保留
    # builder selection saved in the spec.  # 保存在规格中的 TUI/simple 构建器选择
    input_device = None  # 初始化输入设备为 None
    if args.input_device is not None:  # 如果显式提供了输入设备
        spec.input_device = str(args.input_device)  # 覆盖规格中的输入设备
        spec.to_json(args.output)  # 重新保存规格
        input_device = str(args.input_device)  # 记录输入设备
    return int(run_from_spec(spec, input_device=input_device))  # 按规格运行环境并返回退出码


def _cmd_run(args: argparse.Namespace) -> int:  # 定义 run 子命令处理函数
    spec = BuilderSpec.from_json(args.config)  # 从 JSON 文件读取规格
    if __package__:  # 如果以包形式运行
        from scripts.interactive_builder.runner import run_from_spec  # 从包绝对路径导入 run_from_spec
    else:  # 否则
        from runner import run_from_spec  # 从同目录 runner 模块导入 run_from_spec

    return int(run_from_spec(spec, input_device=args.input_device))  # 按规格运行环境并返回退出码


def main(argv: Sequence[str] | None = None) -> int:  # 定义 CLI 主函数
    """Run the interactive-builder command line interface."""  # 函数文档字符串：运行交互式构建器命令行接口
    argv_list = list(sys.argv[1:] if argv is None else argv)  # 取命令行参数（若未传入则用 sys.argv）
    # If no subcommand is provided, treat it as "build" so build-only flags  # 注释：若未提供子命令，则视为 build，从而让 build 专用标志
    # (like --ui) are actually parsed.  # （如 --ui）能被正确解析
    if not argv_list or argv_list[0] not in {"build", "run"}:  # 如果无参数或首参数不是 build/run
        argv_list = ["build", *argv_list]  # 在参数前插入 build 子命令

    parser = argparse.ArgumentParser(prog="dexsuite-builder")  # 创建解析器并设置程序名
    sub = parser.add_subparsers(dest="cmd", required=False)  # 添加子命令解析器

    p_build = sub.add_parser("build", help="Launch the interactive builder.")  # 添加 build 子命令
    _add_build_args(p_build)  # 为 build 子命令添加参数
    p_build.set_defaults(_fn=_cmd_build)  # 设置 build 子命令的处理函数

    p_run = sub.add_parser("run", help="Run from an existing builder spec.")  # 添加 run 子命令
    _add_run_args(p_run)  # 为 run 子命令添加参数
    p_run.set_defaults(_fn=_cmd_run)  # 设置 run 子命令的处理函数

    args = parser.parse_args(argv_list)  # 解析参数
    return int(args._fn(args))  # 调用对应子命令处理函数并返回退出码
