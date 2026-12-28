"""Load DexSuite YAML configuration files."""
# 中文释义：加载 DexSuite 的 YAML 配置文件。

from __future__ import annotations  # 启用延迟注解求值

from importlib.resources import files  # 从包内定位资源
from pathlib import Path  # 路径对象

import yaml  # YAML 解析库
from cattrs import GenConverter  # 结构化序列化转换器


def _config_file(*parts: str):  # 构造配置包下的资源路径
    # 构造 dexsuite.config 包下的配置路径
    path = files("dexsuite.config")  # 取配置包资源根
    for part in parts:  # 逐段拼接
        path = path / part  # 追加路径分量
    return path  # 返回路径


def load_config(name: str) -> dict:  # 加载顶层 YAML 配置
    """Load a top-level DexSuite YAML config file.

    Args:
        name: The basename of the YAML file, without the ``.yaml`` suffix.

    Returns:
        The configuration dictionary loaded from the YAML file.
        Returns an empty dictionary if the file is empty.

    Raises:
        FileNotFoundError: If the specified config file does not exist.
        ValueError: If the file is malformed YAML.
    """
    # 中文释义：加载顶层 DexSuite YAML 配置，返回配置字典（空文件返回空字典）。
    config_path = _config_file(f"{name}.yaml")  # 拼出配置文件路径

    try:  # 尝试加载
        with config_path.open() as f:  # 打开配置文件
            data = yaml.safe_load(f)  # 安全解析 YAML
            return data if data else {}  # 空内容返回空字典
    except FileNotFoundError as err:  # 文件不存在
        raise FileNotFoundError(  # 抛文件未找到错误
            f"Config file not found at {config_path}",  # 报错信息
        ) from err  # 结束文件未找到错误构造
    except (OSError, yaml.YAMLError) as err:  # 读取或解析错误
        raise ValueError(f"Error loading YAML from {config_path}: {err}") from err  # 抛值错误


def load_component_yaml(path: Path) -> dict:  # 加载组件 YAML 配置
    """Load an adapter or component configuration YAML file.

    Args:
        path: YAML file path to load.
    """
    # 中文释义：加载适配器或组件配置 YAML 文件。
    with path.open() as f:  # 打开文件
        return yaml.safe_load(f) or {}  # 安全解析，空内容返回空字典


def load_layout_preset(model: str) -> dict:  # 加载机械臂布局预设
    """Return layout presets for a manipulator model.

    This function attempts to load the YAML file matching the manipulator name.
    If the file does not exist, is empty, or contains a mismatched ``name``, it
    falls back to ``layouts/defaults.yaml``.

    Args:
        model: The manipulator name. This corresponds to the YAML filename.

    Returns:
        The layout preset dictionary.

    Raises:
        FileNotFoundError: If ``layouts/defaults.yaml`` is missing.
        ValueError: If ``layouts/defaults.yaml`` is empty or invalid.
        yaml.YAMLError: If any YAML file fails to parse.
    """
    # 中文释义：返回某机械臂模型的布局预设；文件不存在、为空或 name 不符时回退到 layouts/defaults.yaml。
    preset_path = _config_file("layouts", f"{model}.yaml")  # 拼出预设文件路径

    if not preset_path.exists():  # 文件不存在
        if model == "defaults":  # 本身已是 defaults
            raise FileNotFoundError(  # 抛文件未找到错误
                f"The 'defaults' preset file cannot be found at: {preset_path}",  # 报错信息
            )  # 结束文件未找到错误构造
        return load_layout_preset("defaults")  # 递归回退到 defaults

    try:  # 尝试加载
        with preset_path.open() as f:  # 打开文件
            layout = yaml.safe_load(f)  # 安全解析
    except yaml.YAMLError as err:  # 解析失败
        if model == "defaults":  # 本身已是 defaults
            raise ValueError(f"Failed to load 'defaults' preset: {err}") from err  # 抛值错误
        return load_layout_preset("defaults")  # 递归回退到 defaults

    is_valid_dict = isinstance(layout, dict)  # 判断是否为字典

    if model == "defaults":  # 是 defaults
        if not is_valid_dict:  # 非字典（空或无效）
            raise ValueError(  # 抛值错误
                f"The 'defaults' preset file is invalid or empty: {preset_path}",  # 报错信息
            )  # 结束值错误构造
        return layout  # 返回字典

    if not is_valid_dict or layout.get("name") != model:  # 无效或 name 不匹配
        return load_layout_preset("defaults")  # 回退到 defaults

    return layout  # 返回匹配的预设


def _read_workspaces_yaml() -> dict[str, dict]:  # 读取工作空间 YAML
    """Loads and parses the 'workspaces.yaml' config file.

    This function reads 'dexsuite/config/workspaces.yaml' and returns
    the core manipulator-to-AABB (Axis-Aligned Bounding Box) mapping.
    It's flexible and accepts the mapping at the top level of the YAML
    or nested under a 'workspaces' key.

    Returns:
        A dictionary mapping manipulator names (str) to their
        workspace definitions (dict).

    Example:
            {
                'manip_name': {'min': [x,y,z], 'max': [x,y,z]},
                ...
            }

    Raises:
        FileNotFoundError: If 'workspaces.yaml' is not found at the expected path.
        ValueError: If the file is not a valid YAML mapping, is empty,
                    or has an incorrect structure (e.g., no 'workspaces'
                    key and no top-level mapping).
        yaml.YAMLError: If the file is malformed and cannot be parsed.
    """
    # 中文释义：加载并解析 workspaces.yaml，返回机械臂名到 AABB 的映射；映射可位于顶层或嵌套在 workspaces 键下。
    config_path = _config_file("workspaces.yaml")  # 拼出工作空间配置文件路径

    try:  # 尝试加载
        with config_path.open() as f:  # 打开文件
            data = yaml.safe_load(f)  # 安全解析
    except FileNotFoundError as err:  # 文件不存在
        raise FileNotFoundError(  # 抛文件未找到错误
            f"workspaces.yaml not found at {config_path}. "  # 报错信息前半
            "Define per-manipulator AABBs there.",  # 报错信息后半
        ) from err  # 结束文件未找到错误构造
    except (OSError, yaml.YAMLError) as e:  # 读取或解析错误
        raise ValueError(f"Error loading or parsing {config_path}: {e}") from e  # 抛值错误

    if not isinstance(data, dict):  # 顶层非字典
        raise TypeError(f"{config_path} must be a mapping.")  # 抛类型错误

    w = data.get("workspaces", data)  # 优先取 workspaces 键，否则用顶层
    if not isinstance(w, dict) or not w:  # 非字典或为空
        raise ValueError(  # 抛值错误
            f"{config_path} must define a non-empty 'workspaces' mapping "  # 报错信息前半
            "or a top-level mapping of {manip: {min,max}}.",  # 报错信息后半
        )  # 结束值错误构造
    return w  # 返回映射


def _validate_workspace_entry(  # 校验单个工作空间条目
    workspaces: dict[str, dict],  # 全部工作空间映射
    manip_name: str,  # 机械臂名称
) -> dict[str, list[float]]:  # 返回校验后的 min/max 字典
    # 校验单个机械臂工作空间条目
    spec = workspaces[manip_name]  # 取条目
    if not (isinstance(spec, dict) and "min" in spec and "max" in spec):  # 非字典或缺 min/max
        raise ValueError(  # 抛值错误
            f"workspaces.yaml: entry '{manip_name}' must be a dict "  # 报错信息前半
            "with 'min' and 'max' keys.",  # 报错信息后半
        )  # 结束值错误构造

    try:  # 尝试转数值
        mn = list(map(float, spec["min"]))  # min 转 float 列表
        mx = list(map(float, spec["max"]))  # max 转 float 列表
    except (TypeError, ValueError) as e:  # 转换失败
        raise ValueError(  # 抛值错误
            f"workspaces.yaml: entry '{manip_name}' min/max values "  # 报错信息前半
            "must be lists of numbers.",  # 报错信息后半
        ) from e  # 结束值错误构造

    if len(mn) != 3 or len(mx) != 3:  # 长度非 3
        raise ValueError(  # 抛值错误
            f"workspaces.yaml: entry '{manip_name}' min/max must be 3-length lists.",  # 报错信息
        )  # 结束值错误构造
    if any(lo > hi for lo, hi in zip(mn, mx, strict=False)):  # min 大于 max
        raise ValueError(f"workspaces.yaml: entry '{manip_name}' has min[i] > max[i].")  # 抛值错误

    return {"min": mn, "max": mx}  # 返回校验后条目


def load_workspaces() -> dict[str, dict[str, list[float]]]:  # 加载并校验所有工作空间
    """Load and validate all configured manipulator workspaces."""
    # 中文释义：加载并校验所有已配置机械臂工作空间。
    workspaces = _read_workspaces_yaml()  # 读取工作空间映射
    return {  # 逐个校验并构建结果
        manip_name: _validate_workspace_entry(workspaces, manip_name)  # 校验每个条目
        for manip_name in workspaces  # 遍历所有机械臂名
    }  # 结束字典推导式


def resolve_workspace_strict(manip_name: str) -> dict:  # 严格查找并校验工作空间
    """Finds and validates the workspace for a specific manipulator.

    This performs a strict, exact-match lookup in the 'workspaces.yaml'
    file. No fallbacks are used. If the manipulator is not found or
    its definition is invalid, this function will raise an error.

    Args:
        manip_name: The name of the manipulator to look up (e.g., "franka").

    Returns:
        A dictionary containing the validated workspace AABB, with
        'min' and 'max' keys mapping to 3-element float lists.

    Example:
            {'min': [0.1, 0.2, 0.3], 'max': [0.4, 0.5, 0.6]}

    Raises:
        FileNotFoundError: If 'workspaces.yaml' cannot be found
        (raised by _read_workspaces_yaml).
        ValueError: If the manipulator manip_name is not found in the
                    file, or if its entry is malformed (e.g., missing
                    'min'/'max' keys, non-numeric values, lists are
                    not length 3, or any min value > max value).
        yaml.YAMLError: If 'workspaces.yaml' is malformed
                        (raised by _read_workspaces_yaml).
    """
    # 中文释义：严格精确匹配地查找并校验指定机械臂的工作空间，不做回退；未找到或定义无效则报错。
    wmap = _read_workspaces_yaml()  # 读取工作空间映射
    if manip_name not in wmap:  # 未找到
        raise ValueError(  # 抛值错误
            f"No workspace AABB specified for manipulator '{manip_name}' "  # 报错信息前半
            "in workspaces.yaml.",  # 报错信息后半
        )  # 结束值错误构造

    return _validate_workspace_entry(wmap, manip_name)  # 校验并返回条目


def get_ds_converter() -> GenConverter:  # 创建带自定义钩子的转换器
    """Create a GenConverter instance with custom hooks.

    This function configures a GenConverter to handle specific data types,
    such as tuples and dictionaries, for serialization and deserialization.

    Returns:
        GenConverter: A configured instance of GenConverter.
    """
    # 中文释义：创建带自定义钩子的 GenConverter，用于序列化/反序列化元组、字典等类型。
    c = GenConverter()  # 创建转换器实例
    # Tuples (Vec3, Quat, ResHW, modalities) <-> JSON lists  # 元组与 JSON 列表互转
    c.register_unstructure_hook(tuple, lambda v: list(v))  # 元组序列化时转列表
    c.register_structure_hook(tuple, lambda v, _: tuple(v))  # 列表反序列化时转元组
    # Allow dict[str, object] used in LayoutOptions.params  # 允许 LayoutOptions.params 使用的 dict[str, object]
    c.register_structure_hook(object, lambda v, _: v)  # object 类型原样返回
    return c  # 返回转换器
