"""CLI helpers for automated data-collection scripts."""  # 模块文档字符串：自动化采集脚本 CLI 辅助
# 自动化数据采集脚本的命令行（CLI）辅助函数。

from __future__ import annotations  # 启用延迟注解求值（类型注解字符串化）

from collections.abc import Sequence  # 导入序列抽象基类用于类型标注

try:  # 优先以包内路径导入
    from scripts.automated_data_collection.planner import Planner  # 导入规划器基类
    from scripts.automated_data_collection.utils.runner import run_collection  # 导入采集运行函数
except ModuleNotFoundError:  # pragma: no cover - direct file execution fallback.  # 直接运行本文件时的兜底导入
    from planner import Planner  # type: ignore[no-redef]  # 从本地目录导入规划器基类
    from utils.runner import run_collection  # type: ignore[no-redef]  # 从本地目录导入采集运行函数


def run_planner_script(  # 运行一个规划器脚本
    planner_cls: type[Planner],  # 规划器类（类型）
    argv: Sequence[str] | None = None,  # 可选命令行参数序列
) -> int:  # 返回退出码
    """Run one planner script."""  # 文档字符串：运行一个规划器脚本
    # 中文释义：运行一个基于规划器的采集脚本。
    return run_collection(planner_cls, argv)  # 委托给通用采集运行函数
