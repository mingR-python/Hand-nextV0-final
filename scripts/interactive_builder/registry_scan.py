"""Static registries for the interactive builder.

This module avoids importing the dexsuite package at module import time because
importing the main package can trigger simulation initialization in some
environments.

Instead, it scans the DexSuite source tree for decorators of the form
register_env("name"), register_controller("name"), register_manipulator("name"),
and register_gripper("name").
"""

from __future__ import annotations  # 启用延迟求值的注解

import ast  # Python 抽象语法树解析
import re  # 正则表达式匹配
from collections.abc import Iterable  # 可迭代类型标注
from dataclasses import dataclass  # 数据类装饰器
from importlib.util import find_spec  # 查找模块规格（定位包路径）
from pathlib import Path  # 文件路径操作

_REGISTER_RE = re.compile(  # 编译用于匹配注册装饰器的正则表达式
    r"""@register_(?P<kind>env|controller|manipulator|gripper)\(\s*["'](?P<key>[^"']+)["']\s*\)""",  # 捕获注册种类与名称
)


def _dexsuite_dir() -> Path:  # 定位 dexsuite 包的源码目录
    """Return the filesystem directory of the dexsuite package sources."""
    spec = find_spec("dexsuite")  # 查找 dexsuite 模块的规格
    if spec is None or not spec.submodule_search_locations:  # 未安装或找不到子模块搜索路径
        raise RuntimeError("Could not locate the installed dexsuite package.")  # 抛出错误
    return Path(next(iter(spec.submodule_search_locations)))  # 取第一个搜索路径作为包目录


def _iter_py_files(root: Path) -> Iterable[Path]:  # 递归遍历目录下的 Python 文件
    for p in root.rglob("*.py"):  # 递归匹配所有 .py 文件
        if p.name == "__init__.py":  # 跳过 __init__.py
            continue  # 继续下一个
        if "__pycache__" in p.parts:  # 跳过 __pycache__ 缓存目录
            continue  # 继续下一个
        yield p  # 产出符合条件的文件路径


def _scan_keys(root: Path, *, kind: str) -> list[str]:  # 扫描目录中指定种类的注册键
    keys: set[str] = set()  # 用集合去重
    for path in _iter_py_files(root):  # 遍历所有 Python 文件
        try:  # 尝试以 UTF-8 读取文件
            text = path.read_text(encoding="utf-8")  # 读取源码文本
        except UnicodeDecodeError:  # 非 UTF-8 编码
            # Source files should be utf-8; skip if not.  # 源文件应为 UTF-8，否则跳过
            continue  # 跳过该文件
        for line in text.splitlines():  # 逐行检查
            s = line.strip()  # 去掉首尾空白
            if not s or s.startswith("#"):  # 空行或注释行
                continue  # 跳过
            m = _REGISTER_RE.search(s)  # 用正则查找注册装饰器
            if not m:  # 未匹配
                continue  # 跳过
            if m.group("kind") == kind:  # 注册种类与目标一致
                keys.add(m.group("key"))  # 记录注册名称
    return sorted(keys)  # 返回排序后的键列表


def available_tasks() -> list[str]:  # 列出所有环境任务键
    """Return all environment task keys (from @register_env)."""
    return _scan_keys(_dexsuite_dir() / "environments", kind="env")  # 扫描 environments 目录中的 env 注册


def available_controllers() -> list[str]:  # 列出所有控制器键
    """Return all controller keys (from @register_controller)."""
    return _scan_keys(_dexsuite_dir() / "controllers", kind="controller")  # 扫描 controllers 目录


def available_manipulators() -> list[str]:  # 列出所有机械臂模型键
    """Return all manipulator model keys (from @register_manipulator)."""
    return _scan_keys(_dexsuite_dir() / "models" / "manipulators", kind="manipulator")  # 扫描机械臂模型目录


def available_grippers() -> list[str]:  # 列出所有夹爪模型键
    """Return all gripper model keys (from @register_gripper)."""
    return _scan_keys(_dexsuite_dir() / "models" / "grippers", kind="gripper")  # 扫描夹爪模型目录


@dataclass(frozen=True)  # 不可变数据类
class ManipulatorInfo:  # 机械臂模型的静态信息
    """Static information about a manipulator model."""

    key: str  # 注册键
    kind: str  # "integrated" | "modular" | "unknown"  # 模型种类
    file: Path  # 定义该模型的源文件路径
    cls_name: str | None  # 类名（可空）


def _base_name(expr: ast.expr) -> str | None:  # 提取基类表达式的名称
    if isinstance(expr, ast.Name):  # 简单名称，如 Foo
        return expr.id  # 返回标识符
    if isinstance(expr, ast.Attribute):  # 属性访问，如 mod.Foo
        return expr.attr  # 返回属性名
    return None  # 其他形式无法识别


def _decorator_key(deco: ast.expr, expected_name: str) -> str | None:  # 从装饰器节点提取注册键
    if not isinstance(deco, ast.Call):  # 装饰器必须是调用形式
        return None  # 否则返回 None
    if isinstance(deco.func, ast.Name):  # 装饰器函数为简单名称
        name = deco.func.id  # 取函数名
    elif isinstance(deco.func, ast.Attribute):  # 装饰器函数为属性访问
        name = deco.func.attr  # 取属性名
    else:  # 其他形式
        return None  # 无法识别
    if name != expected_name:  # 函数名不匹配期望
        return None  # 返回 None
    if not deco.args:  # 没有位置参数
        return None  # 返回 None
    v = deco.args[0]  # 取第一个参数
    if isinstance(v, ast.Constant) and isinstance(v.value, str):  # 参数为字符串常量
        return v.value  # 返回字符串值
    return None  # 其他情况返回 None


def _infer_manipulator_kind(base_names: Iterable[str]) -> str:  # 根据基类名推断机械臂种类
    bases = {b for b in base_names if b}  # 过滤空值并去重
    if "IntegratedManipulatorModel" in bases:  # 继承集成式基类
        return "integrated"  # 集成式
    if "ModularManipulatorModel" in bases:  # 继承模块化基类
        return "modular"  # 模块化
    return "unknown"  # 否则未知


def manipulator_infos() -> list[ManipulatorInfo]:  # 返回已注册机械臂的信息列表
    """Return ManipulatorInfo for registered manipulators.

    Notes:
        This is a static AST-based scan. It does not import any simulation
        dependencies and will classify a manipulator as:
        - "integrated" if it inherits IntegratedManipulatorModel
        - "modular" if it inherits ModularManipulatorModel
        - "unknown" otherwise
    """
    root = _dexsuite_dir() / "models" / "manipulators"  # 机械臂模型源码目录
    infos: dict[str, ManipulatorInfo] = {}  # 以注册键为索引收集信息
    for path in _iter_py_files(root):  # 遍历模型源码文件
        try:  # 尝试读取文本
            text = path.read_text(encoding="utf-8")  # 读取源码
        except UnicodeDecodeError:  # 非 UTF-8
            continue  # 跳过
        try:  # 尝试解析语法树
            tree = ast.parse(text, filename=str(path))  # 解析为 AST
        except SyntaxError:  # 语法错误文件
            continue  # 跳过

        for node in tree.body:  # 遍历模块顶层语句
            if not isinstance(node, ast.ClassDef):  # 只关心类定义
                continue  # 跳过其他语句
            keys = [  # 收集该类上的注册键
                k  # 保留非空注册键
                for k in (  # 对每个装饰器提取键
                    _decorator_key(deco, "register_manipulator")  # 提取 register_manipulator 的键
                    for deco in node.decorator_list  # 遍历所有装饰器
                )
                if k is not None  # 过滤 None
            ]
            if not keys:  # 没有注册键的类
                continue  # 跳过
            base_names = [_base_name(b) for b in node.bases]  # 提取所有基类名称
            kind = _infer_manipulator_kind(base_names)  # 推断机械臂种类
            for k in keys:  # 为每个注册键记录信息
                infos[k] = ManipulatorInfo(  # 构造信息对象
                    key=k,  # 注册键
                    kind=kind,  # 种类
                    file=path,  # 源文件路径
                    cls_name=node.name,  # 类名
                )
    return [infos[k] for k in sorted(infos)]  # 按键排序返回


def supported_grippers_for_manipulator(manipulator_key: str) -> list[str] | None:  # 查询机械臂兼容的夹爪
    """Best-effort list of grippers supported by a modular manipulator.

    This reads <name>_adapters.yaml files under dexsuite/models/manipulators/<name>/
    when present and returns the top-level mapping keys (gripper names).

    Returns:
        - list[str]: gripper keys if an adapters YAML is found and parsed.
        - None: if no adapters file exists (unknown compatibility).
    """
    infos = {i.key: i for i in manipulator_infos()}  # 构建键到信息的映射
    info = infos.get(manipulator_key)  # 查找目标机械臂
    if info is None:  # 未注册
        return None  # 返回 None
    search_dir = info.file.parent  # 兼容性文件通常与模型源码同目录
    candidates = sorted(search_dir.glob("*_adapters.yaml"))  # 查找所有适配器 YAML
    if not candidates:  # 没有适配器文件
        return None  # 返回 None

    try:  # 尝试导入 PyYAML
        import yaml  # type: ignore  # 延迟导入 YAML 解析库
    except Exception as e:  # pragma: no cover  # 导入失败（覆盖率标记）
        raise RuntimeError(  # 抛出运行时错误
            "PyYAML is required to read adapters YAML files (pip install pyyaml).",  # 提示安装 PyYAML
        ) from e  # 保留原始异常链

    for path in candidates:  # 遍历候选适配器文件
        data = yaml.safe_load(path.read_text(encoding="utf-8"))  # 安全解析 YAML
        if isinstance(data, dict):  # 顶层为字典
            return sorted(str(k) for k in data)  # 返回其顶层键（夹爪名）
    return None  # 没有可解析的字典


def available_static_cameras() -> list[str]:  # 列出静态相机预设名称
    """Return static camera preset names from config/cameras.yaml."""
    try:  # 尝试导入 PyYAML
        import yaml  # type: ignore  # 延迟导入 YAML 解析库
    except Exception as e:  # pragma: no cover  # 导入失败（覆盖率标记）
        raise RuntimeError(  # 抛出运行时错误
            "PyYAML is required to read cameras.yaml (pip install pyyaml).",  # 提示安装 PyYAML
        ) from e  # 保留原始异常链
    path = _dexsuite_dir() / "config" / "cameras.yaml"  # 相机配置文件路径
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))  # 安全解析配置
    static = cfg.get("static") if isinstance(cfg, dict) else None  # 读取 static 段（若顶层是字典）
    if not isinstance(static, dict):  # static 不是字典
        return []  # 返回空列表
    return sorted(static.keys())  # 返回排序后的相机名
