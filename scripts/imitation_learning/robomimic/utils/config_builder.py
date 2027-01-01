"""Apply DexSuite dataset metadata to robomimic configs.

The training entrypoint uses these helpers to merge dataset-local action and
observation metadata into robomimic config objects. Observation YAML files are
strictly resolved or generated from the dataset HDF5, so config generation does
not silently fall back to an unrelated base template.
"""
# 模块文档字符串：把 DexSuite 数据集元数据应用到 robomimic 配置。
# 训练入口用这些辅助函数把数据集局部的动作与观测元数据合并进 robomimic 配置对象。
# 观测 YAML 文件会被严格解析或从数据集 HDF5 生成，因此配置生成不会悄悄回退到无关的基础模板。

import json  # 导入 json，用于读写 JSON
import sys  # 导入 sys，用于访问标准错误输出
from pathlib import Path  # 导入 Path，用于路径操作

try:  # 尝试导入 PyYAML
    import yaml  # 导入 PyYAML
except ImportError:  # 若未安装
    print("PyYAML is required. Install via: pip install pyyaml", file=sys.stderr)  # 向标准错误打印安装提示
    raise  # 重新抛出异常

try:  # 尝试以包内绝对路径导入观测解析函数
    from scripts.imitation_learning.robomimic.utils.obs_profiles import (  # 从 obs_profiles 导入
        resolve_observation_yaml,  # 观测 YAML 解析函数
    )  # 结束导入
except ModuleNotFoundError:  # 若作为独立模块运行导致包路径失效
    from utils.obs_profiles import resolve_observation_yaml  # 回退到相对导入方式


# --------------- I/O helpers ----------------  # 以下为文件读写辅助函数


def read_json(p: str):  # 定义读取 JSON 的函数
    with Path(p).expanduser().open() as f:  # 展开用户目录后打开文件
        return json.load(f)  # 解析并返回 JSON 内容


def write_json(p: str, obj):  # 定义写出 JSON 的函数
    path = Path(p).expanduser().resolve()  # 展开并解析为绝对路径
    path.parent.mkdir(parents=True, exist_ok=True)  # 确保父目录存在
    with path.open("w") as f:  # 以写模式打开文件
        json.dump(obj, f, indent=2, sort_keys=False)  # 缩进 2 写出 JSON，不排序键


def read_yaml(p: str):  # 定义读取 YAML 的函数
    with Path(p).expanduser().open() as f:  # 展开用户目录后打开文件
        return yaml.safe_load(f)  # 安全解析并返回 YAML 内容


def abspath(path: str) -> str:  # 定义展开并解析路径的函数
    return str(Path(path).expanduser().resolve())  # 返回展开用户目录并解析后的绝对路径字符串


# --------------- dict helpers ----------------  # 以下为字典辅助函数


def deep_set(d: dict, keys: list[str], value):  # 定义按嵌套键列表设置值的函数
    cur = d  # 当前层级从根字典开始
    for k in keys[:-1]:  # 遍历除最后一个外的所有键
        if k not in cur or not isinstance(cur[k], dict):  # 若该键不存在或值非字典
            cur[k] = {}  # 初始化为空字典
        cur = cur[k]  # 进入下一层
    cur[keys[-1]] = value  # 在最后一层设置值


def deep_get(d: dict, keys: list[str], default=None):  # 定义按嵌套键列表取值的函数
    cur = d  # 当前层级从根字典开始
    for k in keys:  # 遍历所有键
        if not isinstance(cur, dict) or k not in cur:  # 若当前不是字典或键不存在
            return default  # 返回默认值
        cur = cur[k]  # 进入下一层
    return cur  # 返回最终取值


# --------------- dataset discovery ----------------  # 以下为数据集发现相关函数


def discover_hdf5(dataset_root: str, override_hdf5: str | None) -> str:  # 定义发现 HDF5 文件路径的函数
    if override_hdf5:  # 若提供了显式覆盖路径
        return abspath(override_hdf5)  # 返回其绝对路径
    h5_dir = Path(dataset_root).expanduser() / "hdf5"  # 构造数据集根目录下的 hdf5 子目录
    if not h5_dir.is_dir():  # 若该目录不存在
        raise FileNotFoundError(f"hdf5 folder not found under {dataset_root}")  # 抛文件不存在错误
    cands = [path for path in h5_dir.iterdir() if path.suffix == ".hdf5"]  # 收集目录下所有 .hdf5 文件
    if not cands:  # 若无候选
        raise FileNotFoundError(f"No .hdf5 files in {h5_dir}")  # 抛文件不存在错误
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)  # 按修改时间降序排序（最新的在前）
    return str(cands[0])  # 返回最新的 HDF5 文件路径


def discover_action_config(  # 定义发现动作配置文件路径的函数
    dataset_root: str,  # 数据集根目录
    override_action_config: str | None,  # 显式覆盖的动作配置路径
) -> str:  # 返回字符串路径
    if override_action_config:  # 若提供了覆盖路径
        p = Path(abspath(override_action_config))  # 使用其绝对路径
    else:  # 否则
        p = Path(dataset_root).expanduser() / "hdf5" / "action_config.json"  # 使用默认的 hdf5/action_config.json
    if not p.is_file():  # 若文件不存在
        raise FileNotFoundError(f"action_config.json not found: {p}")  # 抛文件不存在错误
    return str(p)  # 返回路径字符串


def dataset_variant_name(dataset_root: str) -> str:  # 定义提取数据集变体名的函数
    # e.g., /.../datasets/lift_ur5_allegro/lift -> 'lift_ur5_allegro'
    # 例：/.../datasets/lift_ur5_allegro/lift → 'lift_ur5_allegro'
    return Path(dataset_root).expanduser().resolve().parent.name  # 返回数据集根目录的父目录名（即变体名）


def default_out_path(dataset_root: str, name: str | None) -> str:  # 定义默认输出配置路径的函数
    var = dataset_variant_name(dataset_root)  # 取数据集变体名
    base = name or f"{var}_base"  # 用传入名或“变体名_base”作为基础名
    return str(Path(dataset_root).expanduser() / "hdf5" / f"{base}.json")  # 拼接并返回输出 JSON 路径


# --------------- action_config -> train.* ----------------  # 以下把 action_config 映射到 train.* 配置


def build_action_settings_from_json(  # 定义从 action_config.json 构建动作设置的函数
    action_cfg_json: str,  # 动作配置 JSON 路径
    action_normalization: str = "dataset",  # 动作归一化策略，默认 dataset
):  # 返回动作键与可执行动作配置
    """Return robomimic action keys and executable action config.

    The dataset strategy trusts the converted dataset metadata, where actions
    already normalized by the environment are left untouched and raw continuous
    components use their dataset-specific robomimic normalization. Override
    strategies are intentionally coarse and apply the same normalization to each
    component.
    """
    # 文档字符串：返回 robomimic 动作键与可执行的动作配置。
    # dataset 策略信任转换后的数据集元数据：已被环境归一化的动作保持不变，原始连续分量使用其数据集专属的 robomimic 归一化。
    # 覆盖策略有意较粗糙，对每个分量应用相同归一化。
    ac = read_json(action_cfg_json)  # 读取动作配置 JSON
    action_keys = ac.get("action_keys", [])  # 取动作键列表（缺省空列表）
    if not action_keys:  # 若动作键为空
        raise ValueError("action_config.json missing 'action_keys'.")  # 抛值错误

    action_config = _base_action_config(action_keys)  # 构造基础动作配置（归一化与旋转转换均为 None）
    if action_normalization == "dataset" and "robomimic_action_config" in ac:  # 若用 dataset 策略且 JSON 含现成 robomimic 动作配置
        return action_keys, _validated_action_config(  # 校验后直接返回该配置
            ac["robomimic_action_config"],  # 传入现成配置
            action_keys,  # 传入动作键
        )  # 结束返回

    seen = set()  # 记录已处理动作键的集合
    for seg in ac.get("segments", []):  # 遍历动作分段
        for part in seg.get("parts", []):  # 遍历分段中的动作分量
            key = part.get("robomimic_id")  # 取分量的 robomimic 标识
            if key not in action_config:  # 若该键不在基础动作配置中
                continue  # 跳过
            action_config[key] = _action_config_for_part(part, action_normalization)  # 按分量生成动作配置并写入
            seen.add(key)  # 记录该键已处理

    missing = [key for key in action_keys if key not in seen]  # 筛出缺少动作分量的键
    if missing:  # 若有缺失
        raise ValueError(f"action_config.json missing action parts for: {missing}")  # 抛值错误

    return action_keys, action_config  # 返回动作键与动作配置


def _base_action_config(action_keys: list[str]) -> dict[str, dict[str, object]]:  # 定义构造基础动作配置的内部函数
    return {key: {"normalization": None, "rot_conversion": None} for key in action_keys}  # 每个键初始化为归一化与旋转转换均 None


def _validated_action_config(  # 定义校验现成 robomimic 动作配置的内部函数
    action_config: dict[str, dict[str, object]],  # 现成动作配置
    action_keys: list[str],  # 动作键列表
) -> dict[str, dict[str, object]]:  # 返回校验后的动作配置
    validated = _base_action_config(action_keys)  # 先构造基础配置
    for key in action_keys:  # 遍历每个动作键
        if key not in action_config:  # 若现成配置缺少该键
            raise ValueError(f"robomimic_action_config missing key: {key}")  # 抛值错误
        item = dict(action_config[key])  # 复制该键的配置项
        item["normalization"] = _validate_normalization(item.get("normalization"))  # 校验归一化字段
        item.setdefault("rot_conversion", None)  # 缺省补 rot_conversion=None
        validated[key] = item  # 写入校验后的配置
    return validated  # 返回结果


def _action_config_for_part(  # 定义按动作分量生成配置的内部函数
    part: dict[str, object],  # 动作分量字典
    action_normalization: str,  # 归一化策略
) -> dict[str, object]:  # 返回分量动作配置
    if action_normalization == "dataset":  # 若为 dataset 策略
        normalization = _dataset_normalization_for_part(part)  # 按数据集元数据决定归一化
    elif action_normalization == "none":  # 若为 none 策略
        normalization = None  # 不归一化
    elif action_normalization in ("min_max", "gaussian"):  # 若为 min_max 或 gaussian
        normalization = action_normalization  # 直接使用该归一化
    else:  # 其他非法值
        raise ValueError(  # 抛值错误
            "action_normalization must be one of: dataset, none, min_max, gaussian",  # 提示合法取值
        )  # 结束异常

    config: dict[str, object] = {  # 构造分量动作配置字典
        "normalization": normalization,  # 归一化方式
        "rot_conversion": part.get("rot_conversion"),  # 旋转转换方式
    }  # 结束字典
    action_format = part.get("format")  # 取动作格式
    if action_format is not None:  # 若指定了格式
        config["format"] = action_format  # 写入配置
    convert_at_runtime = part.get("convert_at_runtime")  # 取是否运行时转换
    if convert_at_runtime is not None:  # 若指定了
        config["convert_at_runtime"] = convert_at_runtime  # 写入配置
    return config  # 返回分量配置


def _dataset_normalization_for_part(part: dict[str, object]) -> str | None:  # 定义按数据集元数据决定归一化的内部函数
    if part.get("normalized_in_env", False):  # 若已在环境中归一化
        return None  # 不归一化
    return _validate_normalization(  # 否则校验并返回
        part.get("normalization", part.get("recommended_normalization")),  # 优先取 normalization，回退 recommended_normalization
    )  # 结束返回


def _validate_normalization(value: object) -> str | None:  # 定义校验归一化取值的内部函数
    if value in (None, "none"):  # 若为 None 或 "none"
        return None  # 返回 None
    if value in ("min_max", "gaussian"):  # 若为合法归一化方式
        return str(value)  # 返回字符串
    raise ValueError(f"Unsupported action normalization: {value}")  # 否则抛值错误


# --------------- obs YAML -> observation.modalities.* ----------------  # 以下把观测 YAML 映射到 observation.modalities.*


def resolve_obs_yaml_strict(  # 定义严格解析观测 YAML 路径的函数（不回退基础配置）
    dataset_root: str,  # 数据集根目录
    obs_hint: str | None,  # 观测文件或目录提示
    obs_profile: str | None,  # 观测画像名
    h5_path: str,  # HDF5 文件路径
) -> str:  # 返回观测 YAML 路径
    """Resolve the observation YAML path without falling back to base config.

    An explicit file or directory is used as-is after validation. A profile name
    generates or reuses the dataset-local `obs_<profile>.yaml` file from the HDF5
    observation keys.
    """
    # 文档字符串：解析观测 YAML 路径，不回退基础配置。显式文件或目录校验后按原样使用；
    # 画像名则从 HDF5 观测键生成或复用数据集局部的 obs_<profile>.yaml 文件。
    candidates = ("obs_lowdim.yaml", "obs_cameras.yaml")  # 候选观测文件名（目录查找时按顺序尝试）

    if obs_hint:  # 若提供了显式提示
        obs_path = Path(obs_hint).expanduser().resolve()  # 展开并解析为绝对路径
        if obs_path.is_dir():  # 若提示是目录
            for name in candidates:  # 遍历候选文件名
                p = obs_path / name  # 拼接候选文件路径
                if p.is_file():  # 若文件存在
                    return str(p)  # 返回该路径
            raise FileNotFoundError(  # 目录中找不到候选文件则抛错
                f"No obs YAML found in directory: {obs_path}. Expected one of: {', '.join(candidates)}",  # 提示期望的文件名
            )  # 结束异常
        if not obs_path.is_file():  # 若提示是文件但不存在
            raise FileNotFoundError(f"Obs YAML file not found: {obs_path}")  # 抛文件不存在错误
        return str(obs_path)  # 返回该文件路径

    if obs_profile:  # 若提供了观测画像名
        return str(  # 调用解析函数并返回结果路径
            resolve_observation_yaml(  # 从 HDF5 键解析/生成观测 YAML
                hdf5_path=h5_path,  # 传入 HDF5 路径
                hdf5_dir=Path(dataset_root).expanduser() / "hdf5",  # 传入 HDF5 目录
                obs_yaml=None,  # 不传入现成观测 YAML
                obs_profile=obs_profile,  # 传入画像名
            ),  # 结束调用
        )  # 结束 str 转换

    raise ValueError(  # 两者都未提供则抛错
        "You must provide --obs (file or directory) OR --obs-profile {lowdim,cameras}. "  # 提示必须提供 --obs 或 --obs-profile
        "No fallback to base observation config is allowed.",  # 说明不允许回退基础观测配置
    )  # 结束异常


def apply_observation_yaml(config_obj: dict, obs_yaml_path: str) -> dict:  # 定义把观测 YAML 应用到配置对象的函数
    """YAML schema:
    obs:
      low_dim: [...]
      rgb: [...]
      depth: [...]
    """
    # 文档字符串：YAML 结构为 obs 下含 low_dim/rgb/depth 三个键的列表。
    spec = read_yaml(obs_yaml_path) or {}  # 读取观测 YAML（空则用空字典）
    if "obs" not in spec:  # 若缺少顶层 obs 键
        raise ValueError(f"Obs YAML missing top-level 'obs' key: {obs_yaml_path}")  # 抛值错误

    obs = spec["obs"]  # 取 obs 段
    low_dim = obs.get("low_dim", [])  # 取低维观测键（缺省空列表）
    rgb = obs.get("rgb", [])  # 取 RGB 观测键
    depth = obs.get("depth", [])  # 取深度观测键

    deep_set(config_obj, ["observation", "modalities", "obs", "low_dim"], list(low_dim))  # 写入 low_dim 观测键
    deep_set(config_obj, ["observation", "modalities", "obs", "rgb"], list(rgb))  # 写入 rgb 观测键
    deep_set(config_obj, ["observation", "modalities", "obs", "depth"], list(depth))  # 写入 depth 观测键
    return config_obj  # 返回修改后的配置对象


# --------------- optional strict verification ----------------  # 以下为可选严格校验函数


def _list_obs_keys_in_h5(h5_path: str):  # 定义列出 HDF5 中观测键的内部函数
    import h5py  # 导入 h5py

    with h5py.File(h5_path, "r") as f:  # 打开 HDF5 文件
        demos = list(f["data"].keys())  # 列出 data 组下所有 demo 名
        if not demos:  # 若无 demo
            return set()  # 返回空集合
        demo = demos[0]  # 取第一个 demo
        return set(f[f"data/{demo}/obs"].keys())  # 返回该 demo 观测组下的键集合


def _list_action_keys_in_h5(h5_path: str):  # 定义列出 HDF5 中动作键的内部函数
    import h5py  # 导入 h5py

    present = set()  # 初始化存在的键集合
    with h5py.File(h5_path, "r") as f:  # 打开 HDF5 文件
        demos = list(f["data"].keys())  # 列出所有 demo 名
        if not demos:  # 若无 demo
            return present  # 返回空集合
        demo = demos[0]  # 取第一个 demo
        grp = f[f"data/{demo}"]  # 取该 demo 组
        # top-level datasets under data/<demo> (e.g., "actions", "rewards", ...)
        # data/<demo> 下的顶层数据集（如 "actions"、"rewards" 等）
        for k in grp:  # 遍历该组下的键
            present.add(str(k))  # 加入集合（如 "actions"、"obs"、"action"）
        # descend into data/<demo>/action/* and return as "action/<name>"
        # 下钻 data/<demo>/action/*，并以 "action/<name>" 形式返回
        if "action" in grp and isinstance(grp["action"], h5py.Group):  # 若存在 action 组且确为组
            for name in grp["action"]:  # 遍历 action 组下的分量
                present.add(f"action/{name}")  # 以 "action/<name>" 形式加入集合
    return present  # 返回存在的键集合


def enforce_obs_keys(h5_path: str, obs_yaml_path: str, strict: bool):  # 定义校验观测键是否齐全的函数
    try:  # 尝试导入 h5py
        import h5py  # 导入 h5py  # noqa: F401（导入未直接使用，忽略告警）
    except ImportError:  # 若未安装
        if strict:  # 若为严格模式
            raise RuntimeError(  # 抛运行时错误
                "h5py not installed but --strict-obs-keys was set.",  # 提示信息
            ) from None  # 抑制原始异常链
        print("[WARN] h5py not installed; skipping obs key verification.")  # 打印警告并跳过
        return  # 返回
    wanted = set()  # 初始化期望的观测键集合
    spec = read_yaml(obs_yaml_path) or {}  # 读取观测 YAML
    for group in ("low_dim", "rgb", "depth"):  # 遍历三类观测组
        for k in spec.get("obs", {}).get(group, []) or []:  # 遍历该组下的键
            wanted.add(k)  # 加入期望集合
    if not wanted:  # 若期望集合为空
        if strict:  # 若严格模式
            raise ValueError(f"No obs keys listed in {obs_yaml_path} (strict mode).")  # 抛值错误
        print(f"[WARN] No obs keys listed in {obs_yaml_path}.")  # 打印警告
        return  # 返回
    present = _list_obs_keys_in_h5(h5_path)  # 列出 HDF5 中实际观测键
    missing = sorted(k for k in wanted if k not in present)  # 筛出缺失键并排序
    if missing:  # 若有缺失
        msg = f"Obs keys missing in {Path(h5_path).name}: {missing}"  # 构造缺失提示
        if strict:  # 若严格模式
            raise ValueError(msg)  # 抛值错误
        print("[WARN]", msg)  # 否则打印警告


def enforce_action_keys(h5_path: str, action_keys: list[str] | None, strict: bool):  # 定义校验动作键是否齐全的函数
    if not action_keys:  # 若未提供动作键
        return  # 直接返回
    try:  # 尝试导入 h5py
        import h5py  # 导入 h5py  # noqa: F401（导入未直接使用，忽略告警）
    except ImportError:  # 若未安装
        if strict:  # 若严格模式
            raise RuntimeError(  # 抛运行时错误
                "h5py not installed but --strict-action-keys was set.",  # 提示信息
            ) from None  # 抑制原始异常链
        print("[WARN] h5py not installed; skipping action key verification.")  # 打印警告并跳过
        return  # 返回

    present = _list_action_keys_in_h5(h5_path)  # 列出 HDF5 中实际动作键
    missing = sorted(k for k in action_keys if k not in present)  # 筛出缺失键并排序
    if missing:  # 若有缺失
        msg = (  # 构造缺失提示
            f"Action keys missing in {Path(h5_path).name}: {missing}\n"  # 缺失键列表
            f"  present (sample): {sorted(present)[:20]}"  # 实际存在的键（最多 20 个样例）
        )  # 结束字符串
        if strict:  # 若严格模式
            raise ValueError(msg)  # 抛值错误
        print("[WARN]", msg)  # 否则打印警告
