"""Load DexSuite presets for robomimic imitation-learning runs.

The preset files describe DexSuite-level choices, such as dataset identity,
policy family, and rollout cadence. They are intentionally thinner than
robomimic JSON configs, and are expanded into a concrete robomimic config at
runtime.
"""
# 模块文档字符串：为 robomimic 模仿学习运行加载 DexSuite 预设。
# 预设文件描述 DexSuite 层面的选择，如数据集身份、策略族与 rollout 节奏。
# 它们有意比 robomimic JSON 配置更精简，并在运行时展开为具体的 robomimic 配置。

from __future__ import annotations  # 启用延迟注解求值

from collections.abc import Mapping  # 导入映射类型抽象基类，用于类型判断
from pathlib import Path  # 导入 Path，用于路径操作
from typing import Any  # 导入 Any 类型

import yaml  # 导入 PyYAML，用于解析 YAML 文件

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "config"  # 配置根目录（本文件上两级目录下的 config）
DATASETS_FILE = CONFIG_ROOT / "datasets.yaml"  # 数据集注册表 YAML 文件路径
POLICIES_DIR = CONFIG_ROOT / "policies"  # 策略预设目录
ROLLOUTS_DIR = CONFIG_ROOT / "rollouts"  # rollout 预设目录
BASE_CONFIGS_DIR = CONFIG_ROOT / "base_configs"  # robomimic 基础配置目录

_METADATA_KEYS = {  # 预设中的元数据键集合（应用配置补丁时跳过这些键）
    "description",  # 描述
    "algo_name",  # 算法名
    "obs_profile",  # 观测画像
    "default_sensors",  # 默认传感器
    "no_images",  # 是否无图像
}  # 结束集合
_POLICY_ALIASES = {  # 策略预设别名到规范名的映射
    "bc_mlp": "bc",  # MLP 行为克隆 → bc
    "bc_mlp_lowdim": "bc",  # 低维 MLP 行为克隆 → bc
    "bc_rnn": "bc",  # RNN 行为克隆 → bc
    "bc_rnn_lowdim": "bc",  # 低维 RNN 行为克隆 → bc
    "bc_transformer": "bc",  # Transformer 行为克隆 → bc
    "bc_transformer_lowdim": "bc",  # 低维 Transformer 行为克隆 → bc
    "bc_resnet": "bc",  # ResNet 行为克隆 → bc
    "bc_resnet_cameras": "bc",  # 相机版 ResNet 行为克隆 → bc
    "diffusion_lowdim": "diffusion",  # 低维扩散策略 → diffusion
}  # 结束映射


def load_dataset_registry() -> dict[str, dict[str, Any]]:  # 定义加载数据集注册表的函数
    """Load configured dataset aliases.

    Returns:
        Dataset registry keyed by command-line dataset name.

    Raises:
        FileNotFoundError: When the datasets YAML file is missing.
        ValueError: When the datasets YAML file has an invalid top-level shape.
    """
    # 文档字符串：加载配置的数据集别名。返回以命令行数据集名为键的数据集注册表。
    # FileNotFoundError：数据集 YAML 文件缺失时抛出；ValueError：数据集 YAML 顶层结构非法时抛出。
    registry = _read_yaml(DATASETS_FILE)  # 读取数据集 YAML 文件
    if not isinstance(registry, dict):  # 若顶层不是字典
        raise ValueError(f"Dataset registry must be a mapping: {DATASETS_FILE}")  # 抛值错误
    return {str(key): dict(value or {}) for key, value in registry.items()}  # 将键转字符串、值转字典后返回


def load_policy_preset(name: str) -> dict[str, Any]:  # 定义加载策略预设的函数
    """Load a named policy preset.

    Args:
        name: Policy preset name, with or without the `.yaml` suffix.

    Returns:
        Policy preset dictionary.
    """
    # 文档字符串：加载指定名称的策略预设。参数 name 可带或不带 .yaml 后缀。返回策略预设字典。
    return _load_named_yaml(POLICIES_DIR, _resolve_policy_alias(name))  # 解析别名后从策略目录加载该预设


def load_rollout_preset(name: str) -> dict[str, Any]:  # 定义加载 rollout 预设的函数
    """Load a named rollout preset.

    Args:
        name: Rollout preset name, with or without the `.yaml` suffix.

    Returns:
        Rollout preset dictionary.
    """
    # 文档字符串：加载指定名称的 rollout 预设。参数 name 可带或不带 .yaml 后缀。返回 rollout 预设字典。
    return _load_named_yaml(ROLLOUTS_DIR, name)  # 从 rollout 目录加载该预设


def list_policy_presets() -> list[str]:  # 定义列出策略预设名称的函数
    """List available policy preset names.

    Returns:
        Sorted preset names without file suffixes.
    """
    # 文档字符串：列出可用的策略预设名称。返回排序后的、不含文件后缀的预设名列表。
    return _list_yaml_stems(POLICIES_DIR)  # 返回策略目录下所有 YAML 的文件主干名


def list_rollout_presets() -> list[str]:  # 定义列出 rollout 预设名称的函数
    """List available rollout preset names.

    Returns:
        Sorted preset names without file suffixes.
    """
    # 文档字符串：列出可用的 rollout 预设名称。返回排序后的、不含文件后缀的预设名列表。
    return _list_yaml_stems(ROLLOUTS_DIR)  # 返回 rollout 目录下所有 YAML 的文件主干名


def list_robomimic_base_configs() -> list[str]:  # 定义列出 robomimic 基础配置文件的函数
    """List checked-in robomimic JSON base config filenames.

    Returns:
        Sorted JSON filenames.
    """
    # 文档字符串：列出已检入的 robomimic JSON 基础配置文件名。返回排序后的 JSON 文件名。
    if not BASE_CONFIGS_DIR.is_dir():  # 若基础配置目录不存在
        return []  # 返回空列表
    return sorted(path.name for path in BASE_CONFIGS_DIR.glob("*.json"))  # 返回该目录下所有 JSON 文件名（排序）


def robomimic_base_config_path(name: str) -> Path | None:  # 定义解析基础配置路径的函数
    """Resolve a checked-in robomimic JSON base config by filename.

    Args:
        name: Config filename, with or without the `.json` suffix.

    Returns:
        Resolved config path, or None when no checked-in base config matches.
    """
    # 文档字符串：按文件名解析已检入的 robomimic JSON 基础配置。参数 name 可带或不带 .json 后缀。
    # 返回解析后的路径，无匹配时返回 None。
    filename = name if name.endswith(".json") else f"{name}.json"  # 补全 .json 后缀
    path = BASE_CONFIGS_DIR / filename  # 拼接完整路径
    return path.resolve() if path.is_file() else None  # 文件存在则返回绝对路径，否则 None


def policy_algo_name(policy_preset: Mapping[str, Any] | None) -> str | None:  # 定义获取策略算法名的函数
    """Return the robomimic algorithm requested by a policy preset.

    Args:
        policy_preset: Loaded policy preset, or None.

    Returns:
        Algorithm name, or None when no preset is active.
    """
    # 文档字符串：返回策略预设请求的 robomimic 算法名。无预设时返回 None。
    if policy_preset is None:  # 若无预设
        return None  # 返回 None
    algo_name = policy_preset.get("algo_name")  # 取算法名
    return str(algo_name) if algo_name is not None else None  # 算法名存在则转字符串返回，否则 None


def policy_obs_profile(policy_preset: Mapping[str, Any] | None) -> str | None:  # 定义获取策略观测画像的函数
    """Return the dataset observation profile requested by a policy preset.

    Args:
        policy_preset: Loaded policy preset, or None.

    Returns:
        Observation profile name, or None when the preset leaves it unspecified.
    """
    # 文档字符串：返回策略预设请求的数据集观测画像。预设未指定时返回 None。
    if policy_preset is None:  # 若无预设
        return None  # 返回 None
    obs_profile = policy_preset.get("obs_profile")  # 取观测画像名
    return str(obs_profile) if obs_profile is not None else None  # 存在则转字符串返回，否则 None


def policy_no_images(policy_preset: Mapping[str, Any] | None) -> bool | None:  # 定义判断策略是否跳过图像下载的函数
    """Return whether a policy preset should skip image downloads.

    Args:
        policy_preset: Loaded policy preset, or None.

    Returns:
        Boolean image-download preference, or None when unspecified.
    """
    # 文档字符串：返回策略预设是否应跳过图像下载。未指定时返回 None。
    if policy_preset is None or "no_images" not in policy_preset:  # 若无预设或未含 no_images 键
        return None  # 返回 None
    return bool(policy_preset["no_images"])  # 返回 no_images 的布尔值


def apply_preset_config(config: Any, preset: Mapping[str, Any] | None) -> None:  # 定义原地应用预设配置补丁的函数
    """Apply a preset's robomimic config patch in place.

    Args:
        config: Robomimic config object to mutate.
        preset: Loaded preset with an optional `config` mapping.

    Raises:
        ValueError: When the preset config patch is not a mapping.
    """
    # 文档字符串：原地应用预设的 robomimic 配置补丁。config 为要修改的 robomimic 配置对象，
    # preset 为含可选 config 映射的预设。补丁非映射时抛 ValueError。
    if preset is None:  # 若无预设
        return  # 直接返回
    patch = preset.get("config", {})  # 取预设的 config 补丁（缺省空字典）
    if not isinstance(patch, Mapping):  # 若补丁不是映射
        raise ValueError("Preset 'config' section must be a mapping.")  # 抛值错误
    _apply_mapping(config, patch)  # 递归应用补丁到配置对象


def rollout_arg_defaults(preset: Mapping[str, Any] | None) -> dict[str, Any]:  # 定义获取 rollout 参数默认值的函数
    """Return standalone rollout defaults from a rollout preset.

    Args:
        preset: Loaded rollout preset, or None.

    Returns:
        Dictionary of rollout command defaults.

    Raises:
        ValueError: When the preset rollout args are not a mapping.
    """
    # 文档字符串：从 rollout 预设返回独立 rollout 默认值。返回 rollout 命令默认参数字典。
    # 预设 rollout 参数非映射时抛 ValueError。
    if preset is None:  # 若无预设
        return {}  # 返回空字典
    args = preset.get("rollout_args", {})  # 取 rollout_args 段（缺省空字典）
    if not isinstance(args, Mapping):  # 若非映射
        raise ValueError("Preset 'rollout_args' section must be a mapping.")  # 抛值错误
    return dict(args)  # 返回参数字典副本


def preset_summary(name: str, preset: Mapping[str, Any]) -> str:  # 定义生成预设单行摘要的函数
    """Format one preset for list commands.

    Args:
        name: Preset name.
        preset: Loaded preset mapping.

    Returns:
        One-line preset description.
    """
    # 文档字符串：为列表命令格式化单个预设。返回单行预设描述。
    description = preset.get("description")  # 取预设描述
    return f"{name}: {description}" if description else name  # 有描述则返回“名: 描述”，否则返回名


def _read_yaml(path: Path) -> Any:  # 定义读取 YAML 的内部函数
    if not path.is_file():  # 若文件不存在
        raise FileNotFoundError(f"Config file not found: {path}")  # 抛文件不存在错误
    with path.open("r", encoding="utf-8") as file:  # 以 UTF-8 打开文件
        return yaml.safe_load(file)  # 安全加载 YAML 并返回


def _resolve_policy_alias(name: str) -> str:  # 定义解析策略别名（或去后缀）的内部函数
    stem = name[:-5] if name.endswith(".yaml") else name  # 去掉 .yaml 后缀得到主干名
    return _POLICY_ALIASES.get(stem, stem)  # 有别名则映射，否则返回原名


def _load_named_yaml(directory: Path, name: str) -> dict[str, Any]:  # 定义按名称加载 YAML 的内部函数
    path = _preset_path(directory, name)  # 解析预设文件路径
    data = _read_yaml(path)  # 读取 YAML
    if not isinstance(data, dict):  # 若顶层不是字典
        raise ValueError(f"Preset must be a mapping: {path}")  # 抛值错误
    return data  # 返回数据


def _preset_path(directory: Path, name: str) -> Path:  # 定义解析预设文件路径的内部函数
    stem = name[:-5] if name.endswith(".yaml") else name  # 去掉 .yaml 后缀
    path = directory / f"{stem}.yaml"  # 拼接 .yaml 文件路径
    if not path.is_file():  # 若文件不存在
        known = ", ".join(_list_yaml_stems(directory)) or "<none>"  # 列出已知预设名（无则 "<none>"）
        raise FileNotFoundError(f"Unknown preset '{name}'. Known presets: {known}")  # 抛文件不存在错误并列出已知项
    return path  # 返回路径


def _list_yaml_stems(directory: Path) -> list[str]:  # 定义列出目录下 YAML 主干名的内部函数
    if not directory.is_dir():  # 若目录不存在
        return []  # 返回空列表
    return sorted(path.stem for path in directory.glob("*.yaml"))  # 返回所有 YAML 主干名（排序）


def _apply_mapping(target: Any, patch: Mapping[str, Any]) -> None:  # 定义递归应用映射补丁的内部函数
    for key, value in patch.items():  # 遍历补丁的键值对
        if key in _METADATA_KEYS:  # 若键属于元数据键
            continue  # 跳过（不应用到配置）
        if isinstance(value, Mapping) and _has_child(target, key):  # 若值为映射且目标已有对应子节点
            child = _get_child(target, key)  # 取目标子节点
            if _can_descend(child):  # 若子节点可继续下钻（字典或有键/属性）
                _apply_mapping(child, value)  # 递归应用到子节点
                continue  # 继续下一键
        _set_child(target, key, value)  # 否则直接设置目标该键的值


def _has_child(target: Any, key: str) -> bool:  # 定义判断目标是否有某子节点的内部函数
    if isinstance(target, dict):  # 若目标是字典
        return key in target  # 判断键是否在字典中
    return hasattr(target, key)  # 否则判断对象是否有该属性


def _get_child(target: Any, key: str) -> Any:  # 定义读取目标子节点的内部函数
    if isinstance(target, dict):  # 若目标是字典
        return target[key]  # 按键取值
    return getattr(target, key)  # 否则按属性取值


def _set_child(target: Any, key: str, value: Any) -> None:  # 定义设置目标子节点的内部函数
    if isinstance(target, dict):  # 若目标是字典
        target[key] = value  # 按键赋值
    else:  # 否则
        setattr(target, key, value)  # 按属性赋值


def _can_descend(value: Any) -> bool:  # 定义判断值是否可继续下钻的内部函数
    return (  # 返回以下条件是否成立
        isinstance(value, dict) or hasattr(value, "keys") or hasattr(value, "__dict__")  # 是字典、或有 keys 方法、或有 __dict__
    )  # 结束返回
