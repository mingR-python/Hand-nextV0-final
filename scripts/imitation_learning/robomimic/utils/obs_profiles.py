"""Infer robomimic observation profiles from converted DexSuite datasets.

Observation profiles are dataset-local YAML files because the available keys and
image dimensions come from the recorded environment. Profiles classify each HDF5
observation key into robomimic modalities and keep proprioceptive robot keys
separate from environment state metadata.
"""

from __future__ import annotations  # 启用延迟求值的注解

import shutil  # 文件复制工具
from collections.abc import Iterable  # 可迭代类型标注
from dataclasses import dataclass  # 数据类装饰器
from functools import lru_cache  # 最近最少使用缓存装饰器
from pathlib import Path  # 文件路径操作
from typing import Any, Literal  # 任意类型与字面量类型

import numpy as np  # 数值计算库
import yaml  # YAML 读写库

ObservationProfileName = Literal["lowdim", "cameras"]  # 观测配置名称：低维或相机
LowDimSelection = Literal["all", "proprio", "state"]  # 低维键选择：全部/本体感知/状态

_CONFIG_ROOT = Path(__file__).resolve().parents[1] / "config"  # 配置目录（本文件上两级的 config）
_OBSERVATIONS_FILE = _CONFIG_ROOT / "observations.yaml"  # 观测预设 YAML 文件
_IMAGE_CHANNEL_COUNTS = {1, 3, 4}  # 可能的图像通道数（灰度/RGB/RGBA）
_DEPTH_NAME_TOKENS = ("depth", "distance", "range")  # 深度图像键名特征词
_RGB_NAME_TOKENS = ("rgb", "image", "camera", "cam", "front", "wrist", "overhead")  # RGB 图像键名特征词
_PROPRIO_NAME_TOKENS = (  # 本体感知键名特征词
    "eef",  # 末端执行器
    "tcp",  # 工具中心点
    "joint",  # 关节
    "qpos",  # 关节位置
    "qvel",  # 关节速度
    "qtorque",  # 关节力矩
    "manipulator",  # 机械臂
    "gripper",  # 夹爪
    "robot",  # 机器人
)
_STATE_ROBOT_KEYS = {  # 属于机器人但归为状态的键
    "state_gripper_qpos",  # 夹爪关节位置
    "state_manipulator_eef_pos",  # 机械臂末端位置
}
_STATE_LOW_DIM_ORDER = (  # 状态低维键的优先顺序
    "state_manipulator_eef_pos",  # 机械臂末端位置
    "state_gripper_qpos",  # 夹爪关节位置
    "state_other_cube_pos",  # 其他物体（立方体）位置
    "state_other_target_pos",  # 其他目标位置
)
_STATE_OTHER_EXCLUDE_KEYS = {  # 从状态中排除的键
    "state_other_action",  # 动作
    "state_other_last_action",  # 上一步动作
}


@dataclass(frozen=True)  # 不可变数据类
class ObservationProfile:  # 按 robomimic 模态对 HDF5 观测键分组
    """Group HDF5 observation keys by robomimic modality.

    Attributes:
        low_dim: Keys consumed by low-dimensional encoders.
        rgb: Keys consumed by image encoders.
        depth: Keys consumed by depth encoders.
        proprio: Low-dimensional keys available from robot sensors.
        state: Low-dimensional keys that describe environment or simulator state.
    """

    low_dim: tuple[str, ...]  # 低维编码器使用的键
    rgb: tuple[str, ...]  # 图像编码器使用的 RGB 键
    depth: tuple[str, ...]  # 深度编码器使用的键
    proprio: tuple[str, ...] = ()  # 来自机器人传感器的低维键
    state: tuple[str, ...] = ()  # 描述环境/仿真状态的键


def default_camera_names() -> tuple[str, ...]:  # 返回相机策略使用的默认相机名
    """Return the default camera names used for camera policies."""
    cameras = _observation_preset_mapping().get("cameras", {})  # 读取 cameras 段配置
    if not isinstance(cameras, dict):  # 该段必须是映射
        raise TypeError(f"'cameras' must be a mapping in {_OBSERVATIONS_FILE}")  # 否则报错
    return _string_tuple(cameras.get("default_names", ()))  # 读取 default_names 并转为字符串元组


def task_low_dim_keys(task: str | None) -> tuple[str, ...]:  # 返回某任务配置的低维策略键
    """Return the configured low-dimensional policy keys for a task."""
    if task is None:  # 未指定任务
        return ()  # 返回空元组
    tasks = _observation_preset_mapping().get("tasks", {})  # 读取 tasks 段配置
    if not isinstance(tasks, dict):  # 该段必须是映射
        raise TypeError(f"'tasks' must be a mapping in {_OBSERVATIONS_FILE}")  # 否则报错
    task_spec = tasks.get(str(task)) or tasks.get(_safe_name(task))  # 按原名或规范化名查找任务
    if task_spec is None:  # 未找到任务配置
        return ()  # 返回空元组
    if not isinstance(task_spec, dict):  # 任务配置必须是映射
        raise TypeError(f"Task observation preset must be a mapping: {task}")  # 否则报错
    return _string_tuple(task_spec.get("low_dim", ()))  # 读取 low_dim 列表并转元组


def hdf5_has_visual_observations(hdf5_path: str | Path) -> bool:  # 判断首个 demo 是否含图像/深度观测
    """Return whether the first HDF5 demo contains image or depth observations."""
    import h5py  # 延迟导入 HDF5 读写库

    hdf5_path = Path(hdf5_path).expanduser().resolve()  # 展开用户目录并解析绝对路径
    if not hdf5_path.is_file():  # 文件不存在
        return False  # 返回 False

    with h5py.File(hdf5_path, "r") as file:  # 以只读方式打开 HDF5
        data = file.get("data")  # 读取 data 组
        if data is None or len(data) == 0:  # 无 demo
            return False  # 返回 False
        demo_key = sorted(data.keys())[0]  # 取排序后的第一个 demo 键
        obs_group = file.get(f"data/{demo_key}/obs")  # 读取该 demo 的 obs 组
        if obs_group is None:  # 无 obs 组
            return False  # 返回 False
        for key in obs_group:  # 遍历所有观测键
            dataset = obs_group[key]  # 取数据集
            modality = _classify_observation_key(  # 分类该观测键
                str(key),  # 键名
                tuple(dataset.shape[1:]),  # 去掉时间维后的形状
                np.dtype(dataset.dtype),  # 数据类型
            )
            if modality in {"rgb", "depth"}:  # 若为图像或深度
                return True  # 存在视觉观测
    return False  # 未发现视觉观测


def infer_observation_profile(  # 从 HDF5 首个 demo 推断观测配置
    hdf5_path: str | Path,  # HDF5 数据集路径
    profile_name: ObservationProfileName,  # 要生成的配置名
    exclude_keys: Iterable[str] | None = None,  # 需要排除的观测键
    camera_names: Iterable[str] | None = None,  # 需要保留的相机名字片段
) -> ObservationProfile:  # 返回观测配置
    """Build an observation profile from the first demo in an HDF5 dataset.

    The lowdim profile excludes image-like arrays so accidental camera keys do
    not get wired into low-dimensional encoders. The cameras profile keeps
    low-dimensional keys and adds only the requested visual observations.

    Args:
        hdf5_path: Converted robomimic HDF5 dataset to inspect.
        profile_name: Profile to generate.
        exclude_keys: Observation keys to omit from the generated profile.
        camera_names: Camera name fragments to keep for visual profiles. Defaults
            to None.

    Returns:
        Observation keys grouped by robomimic modality.

    Raises:
        ValueError: When the dataset has no demos, no observations, or an unknown
            profile is requested.
    """
    import h5py  # 延迟导入 HDF5 读写库

    if profile_name not in ("lowdim", "cameras"):  # 校验配置名合法
        raise ValueError(f"Unknown obs profile: {profile_name}")  # 非法名称报错

    hdf5_path = Path(hdf5_path).expanduser().resolve()  # 解析绝对路径
    excluded = {str(key) for key in exclude_keys or ()}  # 排除键转为字符串集合
    selected_cameras = {str(name).lower() for name in camera_names or ()}  # 相机名转小写集合
    low_dim: list[str] = []  # 低维键列表
    rgb: list[str] = []  # RGB 键列表
    depth: list[str] = []  # 深度键列表
    proprio: list[str] = []  # 本体感知键列表
    state: list[str] = []  # 环境状态键列表

    with h5py.File(hdf5_path, "r") as file:  # 只读打开 HDF5
        data = file.get("data")  # 读取 data 组
        if data is None or len(data) == 0:  # 无 demo
            raise ValueError(f"HDF5 dataset has no demos: {hdf5_path}")  # 抛出错误

        demo_key = sorted(data.keys())[0]  # 第一个 demo 键
        obs_group = file.get(f"data/{demo_key}/obs")  # 该 demo 的 obs 组
        if obs_group is None or len(obs_group) == 0:  # 无观测
            raise ValueError(f"HDF5 demo has no obs group: data/{demo_key}/obs")  # 抛出错误

        for key in sorted(obs_group.keys()):  # 按排序遍历观测键
            key_name = str(key)  # 键名转字符串
            if key_name in excluded:  # 命中排除列表
                continue  # 跳过
            dataset = obs_group[key]  # 取数据集
            modality = _classify_observation_key(  # 分类观测键
                key_name,  # 键名
                tuple(dataset.shape[1:]),  # 去时间维形状
                np.dtype(dataset.dtype),  # 数据类型
            )
            _append_profile_key(  # 根据模态追加到对应列表
                key_name,  # 键名
                modality,  # 模态
                selected_cameras,  # 相机过滤集合
                low_dim,  # 低维列表
                rgb,  # RGB 列表
                depth,  # 深度列表
                proprio,  # 本体感知列表
                state,  # 状态列表
            )

    profile = ObservationProfile(  # 构造观测配置
        tuple(low_dim),  # 低维键元组
        tuple(rgb),  # RGB 键元组
        tuple(depth),  # 深度键元组
        proprio=tuple(proprio),  # 本体感知键元组
        state=tuple(state),  # 状态键元组
    )
    if profile_name == "lowdim":  # 低维配置
        return ObservationProfile(  # 去掉所有视觉键
            profile.low_dim,  # 保留低维键
            (),  # 无 RGB
            (),  # 无深度
            proprio=profile.proprio,  # 保留本体感知
            state=profile.state,  # 保留状态
        )
    if not profile.rgb and not profile.depth:  # 相机配置却无视觉键
        raise ValueError(  # 抛出错误
            f"Obs profile 'cameras' was requested, but {hdf5_path} contains no "  # 说明缺少图像
            "image or depth observation keys. Convert without --no-images or use "  # 建议重新转换或换 sensors
            "--sensors state / --sensors proprio.",  # 备选传感器
        )
    return profile  # 返回完整配置


def write_observation_profile_yaml(  # 将观测配置写入 robomimic 可消费的 YAML
    profile: ObservationProfile,  # 观测配置
    out_path: str | Path,  # 输出路径
    low_dim_selection: LowDimSelection = "all",  # 低维分组选择
    task: str | None = None,  # 可选任务名
) -> Path:  # 返回写出路径
    """Write an observation profile in the schema consumed by robomimic configs.

    Args:
        profile: Observation profile to serialize.
        out_path: Destination YAML path.
        low_dim_selection: Low-dimensional group to expose to robomimic.
            Defaults to all.
        task: Optional DexSuite task name used to select a task-specific
            low-dimensional policy profile.

    Returns:
        Resolved path to the written YAML file.
    """
    out_path = Path(out_path).expanduser().resolve()  # 解析输出绝对路径
    out_path.parent.mkdir(parents=True, exist_ok=True)  # 确保父目录存在
    low_dim_keys = _selected_low_dim_keys(  # 选择要暴露的低维键
        profile,  # 观测配置
        low_dim_selection,  # 选择方式
        task=task,  # 任务名
    )
    with out_path.open("w", encoding="utf-8") as file:  # 以 UTF-8 打开输出文件
        yaml.safe_dump(  # 安全地写出 YAML
            {
                "obs": {  # 观测段
                    "low_dim": list(low_dim_keys),  # 低维键列表
                    "rgb": list(profile.rgb),  # RGB 键列表
                    "depth": list(profile.depth),  # 深度键列表
                },
                "groups": {  # 分组段
                    "proprio": list(profile.proprio),  # 本体感知键
                    "state": list(profile.state),  # 状态键
                },
            },
            file,  # 输出文件对象
            sort_keys=False,  # 保持插入顺序
        )
    return out_path  # 返回输出路径


def resolve_observation_yaml(  # 解析或生成数据集本地的观测 YAML
    *,  # 仅关键字参数
    hdf5_path: str | Path,  # HDF5 数据集路径
    hdf5_dir: str | Path,  # 数据集本地元数据目录
    obs_yaml: str | Path | None,  # 显式观测 YAML 路径
    obs_profile: ObservationProfileName | None,  # 命名观测配置
    exclude_keys: Iterable[str] | None = None,  # 需排除的键
    camera_names: Iterable[str] | None = None,  # 需保留的相机名
    low_dim_selection: LowDimSelection = "all",  # 低维分组选择
    task: str | None = None,  # 可选任务名
) -> Path | None:  # 返回观测 YAML 路径或 None
    """Resolve or generate the dataset-local observation YAML file.

    Explicit YAML files are copied beside the HDF5 dataset so generated configs
    are self-contained. Profile names generate deterministic files from the HDF5
    observation shapes when the file is missing.

    Args:
        hdf5_path: Converted robomimic HDF5 dataset to inspect when generating.
        hdf5_dir: Directory that stores dataset-local HDF5 metadata.
        obs_yaml: Explicit observation YAML path, or None to use a profile.
        obs_profile: Named observation profile to generate or reuse. Defaults to
            None.
        exclude_keys: Observation keys to omit from the resolved YAML.
        camera_names: Camera name fragments to keep for visual profiles. Defaults
            to None.
        low_dim_selection: Low-dimensional group to expose to robomimic.
            Defaults to all.
        task: Optional DexSuite task name used to select a task-specific
            low-dimensional policy profile.

    Returns:
        Resolved observation YAML path, or None when no profile or explicit YAML
        is requested.

    Raises:
        FileNotFoundError: When an explicit observation YAML path does not exist.
    """
    hdf5_dir = Path(hdf5_dir).expanduser().resolve()  # 解析元数据目录绝对路径
    excluded = {str(key) for key in exclude_keys or ()}  # 排除键集合
    if obs_yaml is not None:  # 使用显式 YAML
        source = Path(obs_yaml).expanduser().resolve()  # 解析源文件路径
        if not source.is_file():  # 源文件不存在
            raise FileNotFoundError(f"Obs YAML not found: {source}")  # 抛出错误
        hdf5_dir.mkdir(parents=True, exist_ok=True)  # 确保目标目录存在
        dest_name = source.name  # 默认沿用源文件名
        if obs_profile is not None:  # 若同时给定配置名
            dest_name = _observation_yaml_name(  # 按配置名生成目标文件名
                obs_profile,  # 配置名
                dataset_name=Path(hdf5_path).stem,  # 数据集名（去扩展名）
                camera_names=camera_names,  # 相机名
                low_dim_selection=low_dim_selection,  # 低维选择
            )
        dest = hdf5_dir / dest_name  # 目标路径
        if source != dest:  # 源与目标不同
            shutil.copyfile(source, dest)  # 复制文件到目标
        if excluded:  # 存在需排除的键
            _filter_observation_yaml(dest, excluded)  # 过滤目标 YAML
        return dest  # 返回目标路径

    if obs_profile is None:  # 既无 YAML 也无配置名
        return None  # 返回 None

    out_path = hdf5_dir / _observation_yaml_name(  # 按配置名生成输出路径
        obs_profile,  # 配置名
        dataset_name=Path(hdf5_path).stem,  # 数据集名
        camera_names=camera_names,  # 相机名
        low_dim_selection=low_dim_selection,  # 低维选择
    )
    profile = infer_observation_profile(  # 从 HDF5 推断观测配置
        hdf5_path,  # HDF5 路径
        obs_profile,  # 配置名
        exclude_keys=excluded,  # 排除键
        camera_names=camera_names,  # 相机名
    )
    return write_observation_profile_yaml(  # 写出 YAML 并返回路径
        profile,  # 观测配置
        out_path,  # 输出路径
        low_dim_selection,  # 低维选择
        task=task,  # 任务名
    )


def _filter_observation_yaml(path: Path, exclude_keys: set[str]) -> None:  # 从 YAML 中移除指定观测键
    spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}  # 读取并解析 YAML，空则用空字典
    obs = spec.setdefault("obs", {})  # 取 obs 段，缺失则创建
    for group in ("low_dim", "rgb", "depth"):  # 遍历 obs 下的分组
        obs[group] = [key for key in obs.get(group, []) if key not in exclude_keys]  # 过滤排除键
    groups = spec.setdefault("groups", {})  # 取 groups 段，缺失则创建
    for group in ("proprio", "state"):  # 遍历 groups 下的分组
        groups[group] = [  # 过滤排除键
            key for key in groups.get(group, []) if key not in exclude_keys  # 保留未被排除的键
        ]
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")  # 写回过滤后的 YAML


def _observation_yaml_name(  # 生成确定性的观测 YAML 文件名
    obs_profile: ObservationProfileName,  # 配置名
    *,  # 仅关键字参数
    dataset_name: str | None,  # 数据集名
    camera_names: Iterable[str] | None,  # 相机名
    low_dim_selection: LowDimSelection,  # 低维选择
) -> str:  # 返回文件名
    parts = []  # 文件名组成部分
    if dataset_name:  # 有数据集名
        parts.append(_safe_name(dataset_name))  # 规范化后加入
    parts.extend(["obs", obs_profile])  # 加入 obs 与配置名
    if low_dim_selection != "all":  # 非全部低维
        parts.append(low_dim_selection)  # 加入低维选择
    if obs_profile == "cameras":  # 相机配置
        parts.extend(_safe_name(name) for name in camera_names or ())  # 加入规范化的相机名
    return "_".join(parts) + ".yaml"  # 用下划线连接并加扩展名


def _safe_name(value: object) -> str:  # 将值规范化为安全的文件名片段
    return str(value).strip().lower().replace("/", "_").replace(" ", "_")  # 去空白、转小写、替换斜杠与空格


def _selected_low_dim_keys(  # 按选择方式挑选低维键
    profile: ObservationProfile,  # 观测配置
    selection: LowDimSelection,  # 选择方式
    *,  # 仅关键字参数
    task: str | None = None,  # 任务名
) -> tuple[str, ...]:  # 返回挑出的低维键
    if selection == "all":  # 全部
        return profile.low_dim  # 返回全部低维键
    if selection == "proprio":  # 仅本体感知
        task_keys = _available_task_proprio_keys(profile, task)  # 任务配置的本体感知键
        if task_keys:  # 有任务配置
            return task_keys  # 返回任务键
        return profile.proprio or profile.low_dim  # 回退到本体感知或全部低维
    if selection == "state":  # 仅状态
        task_keys = _available_task_low_dim_keys(profile, task)  # 任务配置的低维键
        if task_keys:  # 有任务配置
            return task_keys  # 返回任务键
        selected = tuple(key for key in _STATE_LOW_DIM_ORDER if key in profile.low_dim)  # 按优先顺序选状态键
        if selected:  # 有选中
            return selected  # 返回选中键
        extras = tuple(  # 额外状态键
            key  # 键名
            for key in profile.low_dim  # 遍历低维键
            if (  # 满足以下条件
                key in _STATE_ROBOT_KEYS  # 属于机器人状态键
                or (  # 或
                    key.startswith("state_other_")  # 其他状态前缀
                    and key not in _STATE_OTHER_EXCLUDE_KEYS  # 且不在排除列表
                )
            )
            and key not in selected  # 且尚未被选中
        )
        return selected + extras  # 拼接优先键与额外键
    raise ValueError(f"Unknown low-dimensional selection: {selection}")  # 未知选择方式报错


def _available_task_low_dim_keys(  # 取任务配置中且数据集中存在的低维键
    profile: ObservationProfile,  # 观测配置
    task: str | None,  # 任务名
) -> tuple[str, ...]:  # 返回可用低维键
    configured = task_low_dim_keys(task)  # 任务配置的低维键
    if not configured:  # 无配置
        return ()  # 返回空元组
    available = set(profile.low_dim)  # 数据集中实际存在的低维键
    return tuple(key for key in configured if key in available)  # 保留交集并保持配置顺序


def _available_task_proprio_keys(  # 取任务配置中的本体感知键
    profile: ObservationProfile,  # 观测配置
    task: str | None,  # 任务名
) -> tuple[str, ...]:  # 返回本体感知键
    return tuple(  # 过滤掉其他状态键
        key  # 键名
        for key in _available_task_low_dim_keys(profile, task)  # 遍历任务可用低维键
        if not key.startswith("state_other_")  # 排除 state_other_ 前缀
    )


@lru_cache(maxsize=1)  # 只缓存一次（配置在进程内不变）
def _observation_preset_mapping() -> dict[str, Any]:  # 读取观测预设映射
    if not _OBSERVATIONS_FILE.is_file():  # 配置文件不存在
        return {}  # 返回空字典
    with _OBSERVATIONS_FILE.open("r", encoding="utf-8") as file:  # 以 UTF-8 打开配置
        data = yaml.safe_load(file) or {}  # 安全解析，空则用空字典
    if not isinstance(data, dict):  # 顶层必须是映射
        raise TypeError(f"Observation presets must be a mapping: {_OBSERVATIONS_FILE}")  # 否则报错
    return data  # 返回配置字典


def _string_tuple(value: Any) -> tuple[str, ...]:  # 将值转为字符串元组
    if value is None:  # 空值
        return ()  # 返回空元组
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):  # 不是可迭代或本身是字符串
        raise TypeError(f"Expected a list of strings in {_OBSERVATIONS_FILE}")  # 报错
    return tuple(str(item) for item in value)  # 逐项转字符串并组成元组


def _append_profile_key(  # 根据模态把键追加到对应列表
    key_name: str,  # 键名
    modality: str,  # 模态
    selected_cameras: set[str],  # 选中的相机名
    low_dim: list[str],  # 低维列表
    rgb: list[str],  # RGB 列表
    depth: list[str],  # 深度列表
    proprio: list[str],  # 本体感知列表
    state: list[str],  # 状态列表
) -> None:  # 无返回值
    if modality == "depth":  # 深度模态
        if _camera_selected(key_name, selected_cameras):  # 相机被选中
            depth.append(key_name)  # 加入深度列表
        return  # 返回
    if modality == "rgb":  # RGB 模态
        if _camera_selected(key_name, selected_cameras):  # 相机被选中
            rgb.append(key_name)  # 加入 RGB 列表
        return  # 返回

    low_dim.append(key_name)  # 其余归为低维键
    if _is_proprio_key(key_name):  # 若为本体感知键
        proprio.append(key_name)  # 加入本体感知列表
    else:  # 否则为环境状态
        state.append(key_name)  # 加入状态列表


def _is_proprio_key(key: str) -> bool:  # 判断键是否为本体感知
    lower_key = key.lower()  # 转小写
    return any(token in lower_key for token in _PROPRIO_NAME_TOKENS)  # 命中任一特征词即为本体感知


def _camera_selected(key: str, camera_names: set[str]) -> bool:  # 判断相机键是否被选中
    if not camera_names:  # 未指定相机过滤
        return True  # 默认全部选中
    lower_key = key.lower()  # 键名转小写
    return any(camera_name in lower_key for camera_name in camera_names)  # 任一相机名出现在键名中即选中


def _classify_observation_key(  # 判断观测键的模态
    key: str,  # 键名
    per_step_shape: tuple[int, ...],  # 单步数据形状
    dtype: np.dtype,  # 数据类型
) -> str:  # 返回模态字符串
    lower_key = key.lower()  # 键名转小写
    depth_named = any(token in lower_key for token in _DEPTH_NAME_TOKENS)  # 键名含深度特征词
    rgb_named = any(token in lower_key for token in _RGB_NAME_TOKENS)  # 键名含 RGB 特征词
    image_like = _is_channel_image_shape(per_step_shape) or (  # 判断是否像图像
        len(per_step_shape) == 2 and (depth_named or rgb_named)  # 二维且名字提示图像
    )

    if depth_named and (image_like or len(per_step_shape) >= 2):  # 名字为深度且形状合理
        return "depth"  # 归为深度
    if image_like and (rgb_named or np.issubdtype(dtype, np.integer)):  # 像图像且名字/类型提示 RGB
        return "rgb"  # 归为 RGB
    if image_like:  # 仅像图像
        return "rgb"  # 仍归为 RGB
    return "low_dim"  # 其余归为低维


def _is_channel_image_shape(per_step_shape: tuple[int, ...]) -> bool:  # 判断形状是否为图像
    if len(per_step_shape) == 3 and per_step_shape[-1] in _IMAGE_CHANNEL_COUNTS:  # 末维为通道数（HWC）
        return True  # 是图像
    return len(per_step_shape) == 3 and per_step_shape[0] in _IMAGE_CHANNEL_COUNTS  # 首维为通道数（CHW）
