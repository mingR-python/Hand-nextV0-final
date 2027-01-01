"""Resolve DexSuite asset paths for models, objects, and textures."""
# 中文释义：解析 DexSuite 的模型、物体与纹理资源路径。

from __future__ import annotations  # 启用延迟注解求值

import os  # 操作系统接口，用于读取环境变量
from importlib.resources import files  # 从包内定位资源
from pathlib import Path  # 路径对象

_SUFFIX_PRIORITY: tuple[str, ...] = (".xml", ".urdf", ".obj", ".stl", ".glb", ".ply")  # 资源后缀优先级顺序

# The dexsuite package on PyPI ships every robot and the assets of every task but Close Window and Spray (its window model is
# over PyPI's file-size limit); a clone also has that task's models and the object models no task loads.
# 中文释义：PyPI 上的 dexsuite 包内置所有机器人及各任务资源，但“关窗”和“喷涂”任务除外（其窗户模型超出 PyPI 体积限制）；克隆仓库还含该任务模型及未加载的物体模型。
MISSING_ASSET_HINT = (  # 资源缺失时的提示文本
    "This asset is not in the dexsuite package, which ships every robot and the assets of every task but Close Window "
    "and Spray (its window model is over PyPI's file-size limit). That task and the rest of the object library come "
    "with the repository: https://github.com/anashoussaini/Dexsuite"
)


def _models_path(*parts: str) -> Path:
    # 构造 dexsuite.models 包下的路径
    path = files("dexsuite.models")  # 取包资源根
    for part in parts:  # 逐段拼接
        path = path / part  # 追加路径分量
    return Path(path)  # 转 Path 返回


def package_resource_path(package: str | None, *parts: str) -> str:
    """Return a filesystem path for a resource in an installed package.

    Args:
        package: Package name used to resolve resources.
        parts: Resource path components to append.
    """
    # 中文释义：返回已安装包内资源的文件系统路径。
    if package is None:  # 未指定包名
        raise RuntimeError("Package resource paths require package execution context.")  # 报错
    path = files(package)  # 取包资源根
    for part in parts:  # 逐段拼接
        path = path / part  # 追加路径分量
    return str(Path(path))  # 转字符串返回


def package_asset_path(package: str | None, *parts: str) -> str:
    """Return a filesystem path under a package's assets directory.

    Args:
        package: Package name used to resolve resources.
        parts: Resource path components to append.
    """
    # 中文释义：返回包内 assets 目录下的资源路径。
    return package_resource_path(package, "assets", *parts)  # 拼接 assets 前缀并返回


def root(name: str) -> Path:
    """Return the root directory path for an asset type.

    Checks for a DEXSUITE_<NAME>_DIR environment variable override first.
    If not found, it defaults to the models/<name> directory relative
    to this file's location.

    Args:
        name: The asset category name (e.g., "objects", "textures").

    Returns:
        The resolved, absolute path to the asset root directory.
    """
    # 中文释义：返回某类资源的根目录路径。先检查 DEXSUITE_<NAME>_DIR 环境变量覆盖，否则默认到 models/<name> 目录。
    override = os.environ.get(f"DEXSUITE_{name.upper()}_DIR")  # 读取环境变量覆盖
    if override:  # 若存在覆盖
        return Path(override).expanduser().resolve()  # 展开用户目录并解析绝对路径
    return _models_path(name).resolve()  # 默认返回 models/<name> 的绝对路径


def get_texture_paths(name: str) -> dict[str, str]:
    """Finds all texture component files associated with a given texture name.

    This function searches for a directory under the textures root and maps
    each file to a texture component based on its name. For example, a file
    named wood_planks_normal.png in the wood_planks directory would be
    mapped to the "normal" key. A file named wood_planks.png is assumed to
    be the "diffuse" map.

    Args:
        name: The name of the texture, corresponding to a directory under the textures root (e.g., "wood_planks").

    Returns:
        A dictionary mapping texture component names (e.g., "diffuse", "normal")
        to filesystem paths as strings.

    Raises:
        FileNotFoundError: If the specified texture directory does not exist.
    """
    # 中文释义：查找与给定纹理名关联的所有纹理分量文件，返回“分量名→路径”字典。
    asset_root = root("textures")  # 取纹理根目录
    texture: dict[str, str] = {}  # 初始化结果字典
    direct = (asset_root / name).resolve()  # 拼出纹理目录
    if direct.exists() and direct.is_dir():  # 目录存在
        for file in direct.iterdir():  # 遍历目录内文件
            if file.is_file():  # 仅处理文件
                key = file.stem.split("_")[-1]  # 文件名最后一段作为分量名
                target = name.split("/")[-1]  # 纹理名末段
                if key == target:  # 分量名与纹理名一致
                    texture["diffuse"] = str(file)  # 视为漫反射贴图
                else:  # 否则
                    texture[key] = str(file)  # 以分量名存储路径
        return texture  # 返回结果
    raise FileNotFoundError(f"Texture '{name}' not found under '{asset_root}'. {MISSING_ASSET_HINT}")  # 目录不存在则报错


def _ordered_exts(prefer: str | None) -> tuple[str, ...]:
    """Returns an ordered tuple of extensions based on an optional preference.

    Examples:
        _ordered_exts("urdf") -> (".urdf", ".xml", ".obj", ...)
        _ordered_exts("mesh") -> (".obj", ".stl", ".glb", ...)

    Args:
        prefer: The preferred file type. Can be a specific extension (e.g., "obj"), a category ("mesh"), or an alias ("mjcf").

    Returns:
        A tuple of file extensions, ordered by preference.
    """
    # 中文释义：根据可选偏好返回排序后的扩展名元组。
    if not prefer:  # 无偏好
        return _SUFFIX_PRIORITY  # 返回默认优先级

    prefer_key = prefer.lower().lstrip(".")  # 规范化偏好键（小写、去点）
    if prefer_key == "mjcf":  # mjcf 别名
        prefer_key = "xml"  # 映射为 xml

    preferred = (  # 构造优先扩展名列表
        [".obj", ".stl", ".glb", ".ply"] if prefer_key == "mesh" else [f".{prefer_key}"]  # mesh 类别或具体扩展名
    )

    ordered: list[str] = []  # 有序结果
    seen: set[str] = set()  # 去重集合
    for ext in preferred + list(_SUFFIX_PRIORITY):  # 先遍历偏好再遍历默认
        if ext in _SUFFIX_PRIORITY and ext not in seen:  # 属于合法后缀且未出现过
            ordered.append(ext)  # 加入结果
            seen.add(ext)  # 标记已见
    return tuple(ordered)  # 转元组返回


def get_object_path(name: str, prefer: str | None = None) -> Path:
    """Resolves and returns the primary file path for an object asset.

    This function finds an object file using the following resolution rules:
    1.  If name is a direct path to a file, it is returned.
    2.  If name is a directory, it searches for a file within that directory,
        preferring a file that matches the directory's name (e.g., mug/mug.obj).
    3.  If name is a stem, it searches for a file with a matching extension
        at the root level (e.g., mug.obj).

    Args:
        name: The object identifier. Can be a nested path (e.g., "kitchen/mug"), a directory, or a direct filename.
        prefer: An optional preferred file type: "mjcf", "urdf", "mesh", or a concrete extension like "xml" or "obj".

    Returns:
        The resolved, absolute path to the object file.

    Raises:
        FileNotFoundError: If no matching object file can be found.
        ValueError: If the search within a directory is ambiguous due to
            multiple candidate files.
    """
    # 中文释义：解析并返回物体资源的主文件路径，按“直接文件→目录内同名文件→根级匹配扩展名”的规则查找。
    asset_root = root("objects")  # 取物体根目录

    direct = (asset_root / name).resolve()  # 拼出直接路径
    if direct.exists() and direct.is_file():  # 直接是文件
        return direct  # 直接返回

    base_dir = (asset_root / name).resolve()  # 拼出目录路径
    if base_dir.exists() and base_dir.is_dir():  # 若是目录
        exts = _ordered_exts(prefer)  # 取有序扩展名

        for ext in exts:  # 先找与目录同名的文件
            cand = base_dir / f"{base_dir.name}{ext}"  # 候选：目录名+扩展名
            if cand.exists():  # 存在
                return cand  # 返回

        all_hits: list[Path] = []  # 收集所有候选
        for ext in exts:  # 按扩展名通配查找
            hits = sorted(base_dir.glob(f"*{ext}"))  # 匹配该扩展名的文件
            if len(hits) == 1:  # 唯一匹配
                return hits[0]  # 直接返回
            all_hits.extend(hits)  # 收集命中

        if all_hits:  # 有多个候选
            listed = "\n  ".join(str(p) for p in all_hits)  # 格式化候选列表
            raise ValueError(  # 抛歧义错误
                f"Ambiguous object '{name}', multiple candidates:\n  {listed}",
            )

        raise FileNotFoundError(f"No known object file under '{base_dir}'")  # 目录内无匹配文件则报错

    for ext in _ordered_exts(prefer):  # 在根级按扩展名查找
        cand = (asset_root / f"{name}{ext}").resolve()  # 候选：名字+扩展名
        if cand.exists():  # 存在
            return cand  # 返回

    raise FileNotFoundError(f"Object '{name}' not found under '{asset_root}'. {MISSING_ASSET_HINT}")  # 均未命中则报错
