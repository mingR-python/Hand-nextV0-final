"""Resolve and materialize MJCF assets for Genesis and MuJoCo loaders.

Paths are resolved against the referring XML file first, then against the
installed `dexsuite` package for package-prefixed references. Materialized files
are cached under `DEXSUITE_MJCF_CACHE_DIR` when set, otherwise in the system
temporary directory.
"""
# 中文释义：为 Genesis 与 MuJoCo 加载器解析并物化 MJCF 资源。路径先相对引用它的 XML 解析，再对包前缀引用相对已安装 dexsuite 包解析；物化文件缓存到 DEXSUITE_MJCF_CACHE_DIR（未设置则系统临时目录）。

from __future__ import annotations  # 启用延迟注解求值

import hashlib  # 哈希计算，用于内容寻址
import os  # 操作系统接口，读取环境变量
import tempfile  # 系统临时目录
from importlib.resources import files  # 从包内定位资源
from pathlib import Path  # 路径对象
from xml.etree import ElementTree  # XML 解析（标准库）


def package_path(package: str, *parts: str) -> Path:
    """Return a concrete filesystem path inside an installed package.

    Args:
        package: Importable package name to resolve.
        parts: Path components below the package root.

    Returns:
        Resolved package path as a pathlib object.
    """
    # 中文释义：返回已安装包内的具体文件系统路径。
    path = files(package)  # 取包资源根
    for part in parts:  # 逐段拼接
        path = path / part  # 追加路径分量
    return Path(path)  # 转 Path 返回


def dexsuite_path(*parts: str) -> Path:
    """Return a concrete filesystem path inside the `dexsuite` package.

    Args:
        parts: Path components below the package root.

    Returns:
        Resolved package path as a pathlib object.
    """
    # 中文释义：返回 dexsuite 包内的具体文件系统路径。
    return package_path("dexsuite", *parts)  # 委托 package_path


def parse_xml_root(path: Path) -> ElementTree.Element:
    """Parse a local XML file and return its root element.

    Defused XML is used when available, otherwise the standard library parser is
    used for package-owned files. Parse failures are normalized to `ValueError`
    so callers can report asset-loading errors consistently.

    Args:
        path: Path to an XML file on disk.

    Returns:
        Parsed XML document root element.

    Raises:
        ValueError: When the XML cannot be parsed.
    """
    # 中文释义：解析本地 XML 并返回根元素；优先用 defusedxml（更安全），否则用标准库解析器，解析失败统一归一化为 ValueError。
    try:  # 尝试导入 defusedxml
        from defusedxml import (  # 安全 XML 解析器
            ElementTree as DefusedElementTree,  # type: ignore[import-not-found]  # 重命名元素树
        )
        from defusedxml.common import (  # type: ignore[import-not-found]  # 导入异常类
            DefusedXmlException,
        )
    except ImportError:  # 未安装 defusedxml
        try:  # 使用标准库解析
            return ElementTree.parse(path).getroot()  # noqa: S314  # 解析并返回根
        except ElementTree.ParseError as exc:  # 解析失败
            raise ValueError(f"Invalid MJCF XML: {path}") from exc  # 归一化为 ValueError

    try:  # 使用 defusedxml 解析
        return DefusedElementTree.parse(path).getroot()  # 解析并返回根
    except (ElementTree.ParseError, DefusedXmlException) as exc:  # 解析失败
        raise ValueError(f"Invalid MJCF XML: {path}") from exc  # 归一化为 ValueError


def resolve_mjcf_path(raw: str, *, base_dir: Path) -> Path | None:
    """Resolve an MJCF path string to an existing absolute path.

    Args:
        raw: Raw path value from an MJCF file attribute.
        base_dir: Directory of the XML file containing the path.

    Returns:
        Existing absolute path, or `None` when the path cannot be resolved.
    """
    # 中文释义：把 MJCF 路径字符串解析为存在的绝对路径。
    value = str(raw).strip()  # 去除空白
    path = Path(value)  # 转 Path
    if path.is_absolute():  # 绝对路径
        return path if path.exists() else None  # 存在则返回，否则 None

    candidate = (base_dir / path).resolve()  # 相对引用 XML 目录解析
    if candidate.exists():  # 存在
        return candidate  # 返回

    if value.startswith(("dexsuite/", "dexsuite\\")):  # 包前缀引用
        suffix = value.split("/", 1)[1] if "/" in value else value.split("\\", 1)[1]  # 去掉前缀取后缀
        package_candidate = dexsuite_path(*Path(suffix).parts).resolve()  # 在 dexsuite 包内解析
        if package_candidate.exists():  # 存在
            return package_candidate  # 返回

    return None  # 均未命中返回 None


def materialize_mjcf(root_xml: Path) -> Path:
    """Return a merged MJCF file with includes inlined and file paths resolved.

    The output file is content-addressed from the root XML and all included
    files. Existing cache hits are returned without rewriting the cache file.

    Args:
        root_xml: Root MJCF XML file path.

    Returns:
        Path to the materialized MJCF file.
    """
    # 中文释义：返回合并后的 MJCF 文件（内联 include 并解析文件路径）。输出按根 XML 及所有包含文件内容寻址，命中缓存直接返回。
    root_xml = root_xml.resolve()  # 解析根 XML 绝对路径
    deps = _collect_mjcf_includes(root_xml)  # 收集全部依赖（根 + include）
    digest = hashlib.sha256()  # 初始化 SHA-256
    for path in deps:  # 遍历依赖
        digest.update(path.read_bytes())  # 累计各文件字节

    output = _mjcf_cache_dir() / f"{digest.hexdigest()}.xml"  # 按哈希生成缓存文件名
    if output.exists():  # 缓存命中
        return output  # 直接返回

    mjcf_root = parse_xml_root(root_xml)  # 解析根元素
    _expand_includes_inplace(mjcf_root, base_dir=root_xml.parent)  # 就地内联 include
    _merge_compilers_inplace(mjcf_root)  # 就地合并 compiler 标签
    _rewrite_file_attribs_to_abs(mjcf_root, base_dir=root_xml.parent)  # 把 file 属性改写为绝对路径
    ElementTree.ElementTree(mjcf_root).write(  # 写出合并结果
        output,
        encoding="utf-8",  # UTF-8 编码
        xml_declaration=True,  # 带 XML 声明
    )
    return output  # 返回输出路径


def _mjcf_cache_dir() -> Path:
    # 返回 MJCF 缓存目录
    override = os.environ.get("DEXSUITE_MJCF_CACHE_DIR")  # 读环境变量覆盖
    path = (  # 确定缓存路径
        Path(override).expanduser().resolve()
        if override
        else (Path(tempfile.gettempdir()) / "dexsuite_mjcf").resolve()
    )
    path.mkdir(parents=True, exist_ok=True)  # 确保目录存在
    return path  # 返回目录


def _collect_mjcf_includes(path: Path) -> tuple[Path, ...]:
    # 递归收集 MJCF 及其所有 include 依赖
    seen: set[Path] = set()  # 去重集合
    collected: list[Path] = []  # 收集列表

    def walk(current: Path) -> None:  # 递归遍历函数
        resolved = current.resolve()  # 解析绝对路径
        if resolved in seen:  # 已访问
            return  # 跳过
        seen.add(resolved)  # 标记已访问
        collected.append(resolved)  # 记录
        root = parse_xml_root(resolved)  # 解析 XML
        for include in root.iter("include"):  # 遍历 include 标签
            relative = include.attrib.get("file")  # 取 file 属性
            if not relative:  # 缺失 file 属性
                raise ValueError(f"MJCF include missing 'file' attribute in {resolved}")  # 报错
            include_path = (resolved.parent / relative).resolve()  # 解析包含文件路径
            if include_path.exists():  # 存在
                walk(include_path)  # 递归收集

    walk(path)  # 从根开始收集
    return tuple(collected)  # 转元组返回


def _expand_includes_inplace(root: ElementTree.Element, *, base_dir: Path) -> None:
    # 就地展开 include 标签
    index = 0  # 当前索引
    while index < len(root):  # 遍历根的子元素
        child = root[index]  # 取当前子元素
        if child.tag != "include":  # 非 include 标签
            _expand_includes_inplace(child, base_dir=base_dir)  # 递归处理子元素
            index += 1  # 索引前进
            continue  # 继续

        relative = child.attrib.get("file")  # 取 file 属性
        if not relative:  # 缺失 file 属性
            raise ValueError("MJCF include tag is missing a 'file' attribute.")  # 报错
        include_path = resolve_mjcf_path(relative, base_dir=base_dir)  # 解析包含文件路径
        if include_path is None:  # 未找到
            raise FileNotFoundError(  # 抛文件未找到错误
                f"MJCF include file not found: '{relative}' (base_dir={base_dir})",
            )

        include_root = parse_xml_root(include_path)  # 解析包含文件根
        if include_root.tag != "mujocoinclude":  # 根标签不符
            raise ValueError(  # 抛值错误
                f"Expected <mujocoinclude> root in {include_path}, "
                f"got <{include_root.tag}>.",
            )

        root.remove(child)  # 移除 include 标签
        insert_at = index  # 插入位置
        inserted = 0  # 已插入计数
        for include_child in list(include_root):  # 遍历包含文件子元素
            root.insert(insert_at, include_child)  # 插入到原 include 位置
            _expand_includes_inplace(include_child, base_dir=include_path.parent)  # 递归展开子元素
            insert_at += 1  # 插入位置后移
            inserted += 1  # 计数加一
        index += inserted  # 索引跳过已插入的元素


def _merge_compilers_inplace(root: ElementTree.Element) -> None:
    # 就地合并多个 compiler 标签
    compilers = [child for child in list(root) if child.tag == "compiler"]  # 收集 compiler 标签
    if len(compilers) <= 1:  # 不超过一个
        return  # 无需合并

    merged: dict[str, str] = {}  # 合并结果字典
    for compiler in compilers:  # 遍历每个 compiler
        for key, value in compiler.attrib.items():  # 遍历属性
            if key not in merged or merged[key] == "":  # 键缺失或值为空
                merged[key] = value  # 写入合并值
    for compiler in compilers:  # 移除所有 compiler
        root.remove(compiler)  # 删除
    root.insert(0, ElementTree.Element("compiler", attrib=merged))  # 在最前插入合并后的 compiler


def _rewrite_file_attribs_to_abs(root: ElementTree.Element, *, base_dir: Path) -> None:
    # 把所有 file 属性改写为绝对路径
    for element in root.iter():  # 遍历所有元素
        raw = element.attrib.get("file")  # 取 file 属性
        if not raw:  # 无 file 属性
            continue  # 跳过
        resolved = resolve_mjcf_path(raw, base_dir=base_dir)  # 解析路径
        if resolved is not None:  # 解析成功
            element.attrib["file"] = str(resolved)  # 写回绝对路径


__all__ = ["dexsuite_path", "materialize_mjcf", "package_path", "parse_xml_root"]  # 模块公开接口
