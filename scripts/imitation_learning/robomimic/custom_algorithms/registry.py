"""Register DexSuite's own robomimic algorithms with robomimic's registries."""  # 模块文档字符串：把 DexSuite 自有的 robomimic 算法注册到 robomimic 的注册表中

from __future__ import annotations  # 启用延迟注解求值

import importlib  # 导入 importlib，用于动态导入模块
import pkgutil  # 导入 pkgutil，用于遍历包内子模块
from functools import lru_cache  # 导入 LRU 缓存装饰器，避免重复注册
from pathlib import Path  # 导入 Path，用于构造文件路径


@lru_cache(maxsize=1)  # 用 LRU 缓存（容量 1）包装函数，保证注册只执行一次
def register_custom_algorithms() -> None:  # 定义自定义算法注册函数（无返回值）
    """Import every module of this package so robomimic knows its algorithms.

    The package ships its own ACT (act.py, act_config.py, act_nets.py), the code
    behind the DexSuite paper's ACT results; robomimic 0.5.0 has no ACT. robomimic's
    registries are plain dicts, so if a robomimic release brings its own "act", the
    local one replaces it here, once and with a message, and robomimic's ACT
    modules are never imported by this package.
    """
    # 文档字符串：导入本包的每个模块，使 robomimic 认识这些算法。
    # 本包自带 ACT 实现（act.py、act_config.py、act_nets.py），即 DexSuite 论文 ACT 结果的代码；
    # robomimic 0.5.0 没有 ACT。robomimic 的注册表是普通字典，所以即使 robomimic 新版本自带 "act"，
    # 本地的实现也会在此处替换它（仅一次，并打印提示），且本包绝不会导入 robomimic 的 ACT 模块。
    before = _registered_algorithms()  # 记录导入本地模块前已注册的算法快照
    _import_local_modules()  # 导入本包所有本地模块，触发各算法注册
    for name, entry in _registered_algorithms().items():  # 遍历注册后每个算法条目
        previous = before.get(name)  # 取该算法注册前的旧条目
        if previous is not None and previous != entry and not _is_local(previous):  # 若旧条目存在、被替换且非本地实现
            print(f"[robomimic] '{name}' is DexSuite's own {name}, not robomimic's")  # 打印提示：该算法为 DexSuite 自有实现而非 robomimic 的


def _registered_algorithms() -> dict[str, tuple[object, object]]:  # 定义读取已注册算法的函数，返回名称到（配置、工厂函数）的映射
    from robomimic.algo.algo import REGISTERED_ALGO_FACTORY_FUNCS  # 导入 robomimic 的算法工厂函数注册表
    from robomimic.config.base_config import REGISTERED_CONFIGS  # 导入 robomimic 的配置类注册表

    names = set(REGISTERED_CONFIGS) | set(REGISTERED_ALGO_FACTORY_FUNCS)  # 合并两个注册表的键名集合
    return {  # 构造并返回名称到（配置、工厂函数）元组的字典
        name: (REGISTERED_CONFIGS.get(name), REGISTERED_ALGO_FACTORY_FUNCS.get(name))  # 分别取值，缺失则为 None
        for name in names  # 遍历所有键名
    }


def _is_local(entry: tuple[object, object]) -> bool:  # 定义判断某注册条目是否为本包本地实现的函数
    return all(  # 要求元组中所有对象都满足本地判定
        obj is None or str(getattr(obj, "__module__", "")).startswith(f"{__package__}.")  # 对象为空或其模块名以本包名开头
        for obj in entry  # 遍历元组中的配置与工厂函数
    )


def _import_local_modules() -> None:  # 定义导入本包所有本地模块的函数
    package = __package__  # 取当前包名
    package_dir = Path(__file__).resolve().parent  # 取当前文件所在目录的绝对路径
    for module in pkgutil.iter_modules([str(package_dir)]):  # 遍历该目录下的所有子模块
        if module.name in {"registry"} or module.name.startswith("_"):  # 跳过 registry 自身以及以下划线开头的模块
            continue
        importlib.import_module(f"{package}.{module.name}")  # 动态导入该子模块以触发其注册逻辑
