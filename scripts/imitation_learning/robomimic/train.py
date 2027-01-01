#!/usr/bin/env python3  # 脚本解释器声明（Unix 可执行脚本）
"""DexSuite robomimic training entrypoint.

This wraps the upstream robomimic train script with dataset preparation:
  1. resolve a logical dataset name through config/datasets.yaml,
  2. download / reuse a LeRobot dataset,
  3. convert it to robomimic HDF5 when needed,
  4. merge policy and rollout presets into a robomimic config,
  5. generate exact action and observation settings from dataset metadata,
  6. call robomimic's standard train loop, including DexSuite rollouts.

The managed layout is:
  datasets/<task>/lerobot/<repo-or-run>/
  datasets/<task>/hdf5/<dataset>.hdf5
  datasets/<task>/hdf5/action_config.json
  datasets/<task>/hdf5/obs_*.yaml
  datasets/<task>/configs/<experiment>.json
  runs/imitation_learning/robomimic/<task>/<robomimic output tree>
"""

from __future__ import annotations  # 启用延迟求值的注解

import argparse  # 命令行参数解析
import json  # JSON 读写
import shutil  # 文件/目录操作
import sys  # 系统接口（退出码等）
import traceback  # 异常堆栈格式化
from contextlib import contextmanager  # 上下文管理器装饰器
from dataclasses import dataclass  # 数据类装饰器
from functools import lru_cache  # 最近最少使用缓存
from pathlib import Path  # 文件路径操作
from typing import Any  # 任意类型


def _require_robomimic() -> None:  # 校验已安装正确版本的 robomimic
    """robomimic 0.5.0 is needed and is not on PyPI: say how to get it instead of failing deep in an import."""
    import importlib.metadata  # 读取已安装包的元数据

    how = 'pip install -e ".[il]" && python -m scripts.imitation_learning.robomimic.install'  # 安装命令提示
    try:  # 尝试读取 robomimic 版本
        version = importlib.metadata.version("robomimic")  # 获取已安装版本号
    except importlib.metadata.PackageNotFoundError:  # 未安装
        raise SystemExit(f"robomimic is not installed. From the repository root: {how}") from None  # 提示并退出
    if not version.startswith("0.5."):  # 版本不是 0.5.x
        raise SystemExit(f"robomimic {version} is installed; these recipes need 0.5.0 (PyPI only has 0.3.0): {how}")  # 提示并退出


_require_robomimic()  # 导入时即执行版本校验

import robomimic.utils.torch_utils as TorchUtils  # noqa: E402  # robomimic 的 torch 设备工具
from huggingface_hub import snapshot_download  # noqa: E402  # 下载 HF 数据集快照
from robomimic.config import config_factory  # noqa: E402  # robomimic 配置工厂


try:  # 优先按包路径导入
    from scripts.imitation_learning.robomimic.custom_algorithms import (  # 导入自定义算法注册
        register_custom_algorithms,  # 注册自定义算法函数
    )
    from scripts.imitation_learning.robomimic.utils import config_store  # 配置存取模块
    from scripts.imitation_learning.robomimic.utils.obs_profiles import (  # 观测配置相关函数
        default_camera_names,  # 默认相机名
        hdf5_has_visual_observations,  # 判断 HDF5 是否含视觉观测
        resolve_observation_yaml,  # 解析/生成观测 YAML
    )
    from scripts.imitation_learning.robomimic.utils.rollout_env import (  # rollout 环境相关
        ensure_dexsuite_rollout_patches,  # 安装 rollout 补丁
        obs_keys_from_config,  # 从配置提取观测键
    )
except ModuleNotFoundError:  # 作为独立脚本运行时回退到相对导入
    from custom_algorithms import register_custom_algorithms  # 注册自定义算法
    from utils import config_store  # 配置存取模块
    from utils.obs_profiles import (  # 观测配置函数
        default_camera_names,  # 默认相机名
        hdf5_has_visual_observations,  # 是否含视觉观测
        resolve_observation_yaml,  # 解析观测 YAML
    )
    from utils.rollout_env import ensure_dexsuite_rollout_patches, obs_keys_from_config  # rollout 环境工具


@dataclass(frozen=True)  # 不可变数据类
class DatasetSpec:  # 数据集规格
    name: str  # 数据集名称
    repo_id: str | None = None  # HF 仓库 ID 或本地路径
    task: str | None = None  # 任务名
    obs_yaml: str | None = None  # 观测 YAML 路径
    obs_profile: str | None = None  # 观测配置名
    camera_names: tuple[str, ...] = ()  # 相机名元组
    obs_exclude_keys: tuple[str, ...] = ()  # 需排除的观测键
    h5_basename: str | None = None  # HDF5 基名
    action_normalization: str = "dataset"  # 动作归一化方式
    revision: str | None = None  # HF 数据集版本
    no_images: bool | None = None  # 是否不存图像
    default_sensors: str | None = None  # 默认传感器类型


@dataclass(frozen=True)  # 不可变数据类
class PreparedDataset:  # 已准备数据集的信息
    key: str  # 数据集键
    task: str  # 任务名
    task_root: Path  # 任务根目录
    raw_root: Path | None  # 原始 LeRobot 根目录
    hdf5_dir: Path  # HDF5 目录
    hdf5_path: Path  # HDF5 文件路径
    action_config_path: Path  # 动作配置路径
    action_normalization: str  # 动作归一化方式
    obs_yaml_path: Path | None  # 观测 YAML 路径
    configs_dir: Path  # 配置输出目录
    runs_dir: Path  # 运行输出目录


@lru_cache(maxsize=1)  # 只缓存一次
def _converter_module():  # 延迟导入转换模块
    try:  # 优先按包路径
        from scripts.imitation_learning.robomimic.utils import converter  # 包内转换模块
    except ModuleNotFoundError:  # 回退
        from utils import converter  # 同目录转换模块

    return converter  # 返回模块


@lru_cache(maxsize=1)  # 只缓存一次
def _config_module():  # 延迟导入配置构建模块
    try:  # 优先按包路径
        from scripts.imitation_learning.robomimic.utils import config_builder  # 包内配置构建模块
    except ModuleNotFoundError:  # 回退
        from utils import config_builder  # 同目录配置构建模块

    return config_builder  # 返回模块


@lru_cache(maxsize=1)  # 只缓存一次
def _dataset_registry() -> dict[str, dict[str, Any]]:  # 加载数据集注册表
    return config_store.load_dataset_registry()  # 从配置存取模块读取


def _config_file_path(value: str | None) -> Path | None:  # 解析配置 JSON 文件路径
    if value is None:  # 未提供
        return None  # 返回 None
    path = Path(value).expanduser()  # 展开用户目录
    if path.is_file():  # 是现有文件
        return path.resolve()  # 返回绝对路径
    if path.suffix.lower() == ".json":  # 以 .json 结尾
        base_config = config_store.robomimic_base_config_path(path.name)  # 查基础配置路径
        if base_config is not None:  # 找到基础配置
            return base_config  # 返回
        return path.resolve()  # 返回解析后的路径
    return None  # 其他情况返回 None


def _config_is_preset(args: argparse.Namespace) -> bool:  # 判断 --config 是否为预设名
    return args.config is not None and _config_file_path(args.config) is None  # 有值且不是文件即预设


def _dataset_file_path(value: str | None) -> Path | None:  # 解析 HDF5 数据集文件路径
    if value is None:  # 未提供
        return None  # 返回 None
    path = Path(value).expanduser()  # 展开用户目录
    if path.is_file() or path.suffix.lower() in {".h5", ".hdf5"}:  # 文件存在或扩展名匹配
        return path.resolve()  # 返回绝对路径
    return None  # 否则 None


def _load_policy_preset(args: argparse.Namespace) -> dict[str, Any] | None:  # 加载策略预设
    if args.policy_preset is not None:  # 显式指定了策略预设
        return config_store.load_policy_preset(args.policy_preset)  # 加载该预设
    if _config_is_preset(args):  # --config 是预设名
        args.policy_preset = args.config  # 复用为策略预设名
        return config_store.load_policy_preset(args.config)  # 加载预设
    if args.config is None and args.algo is None:  # 未指定配置与算法
        args.policy_preset = "bc"  # 默认使用 bc 预设
        return config_store.load_policy_preset(args.policy_preset)  # 加载 bc 预设
    return None  # 否则不加载预设


def _load_rollout_preset(args: argparse.Namespace) -> dict[str, Any] | None:  # 加载 rollout 预设
    if args.rollout_preset is not None:  # 显式指定
        return config_store.load_rollout_preset(args.rollout_preset)  # 加载该预设
    if args.config is None or _config_is_preset(args):  # 未给配置或配置是预设
        args.rollout_preset = "standard"  # 默认 standard
        return config_store.load_rollout_preset(args.rollout_preset)  # 加载
    return None  # 否则 None


def _robomimic_train(config, *, device, resume: bool) -> None:  # 调用 robomimic 训练循环
    if config.experiment.rollout.enabled:  # 若启用 rollout
        ensure_dexsuite_rollout_patches(obs_keys_from_config(config))  # 安装 DexSuite rollout 补丁

    import robomimic.scripts.train as train_module  # 延迟导入 robomimic 训练模块

    with (  # 组合多个补丁上下文
        _dataloader_cpu_generator_patch(),  # 数据加载器 CPU 生成器补丁
        _diffusion_policy_ema_patch(),  # 扩散策略 EMA 兼容补丁
        _skip_visual_obs_normalization_patch(),  # 跳过视觉观测归一化补丁
        _checkpoint_saving_patch(  # checkpoint 保存补丁
            enabled=bool(config.experiment.save.enabled),  # 是否启用保存
            train_module=train_module,  # 训练模块
        ),
    ):
        train_module.train(config, device=device, resume=resume)  # 执行训练


@contextmanager  # 上下文管理器
def _dataloader_cpu_generator_patch():  # 将随机生成器固定到 CPU 的补丁
    import torch  # 延迟导入 torch
    from torch.utils.data import DataLoader  # 数据加载器

    original_generator = torch.Generator  # 保存原始 Generator
    original_iter = DataLoader.__iter__  # 保存原始 __iter__

    def generator(*args, **kwargs):  # 包装后的 Generator
        if kwargs.get("device") is not None:  # 若指定了 device
            kwargs["device"] = "cpu"  # 强制 CPU
        elif args and str(args[0]).startswith("cuda"):  # 位置参数为 cuda
            args = ("cpu", *args[1:])  # 替换为 CPU
        return original_generator(*args, **kwargs)  # 调用原始构造

    def iter_with_generator_device(self):  # 包装后的迭代器
        generator = getattr(self, "generator", None)  # 取数据加载器的生成器
        # Genesis sets the global default device to cuda once a rollout env is  # Genesis 会把默认设备设为 cuda
        # created; samplers hold cpu generators, so pin iteration to cpu.  # 采样器持有 CPU 生成器，迭代时固定 CPU
        generator_device = getattr(generator, "device", None) or torch.device("cpu")  # 生成器设备或 CPU
        with torch.device(generator_device):  # 在该设备上下文下迭代
            iterator = original_iter(self)  # 调用原始迭代
        return _DeviceBoundDataLoaderIterator(iterator, generator_device, torch)  # 包装为绑定设备的迭代器

    torch.Generator = generator  # 替换 Generator
    DataLoader.__iter__ = iter_with_generator_device  # 替换迭代方法
    try:  # 进入上下文
        yield  # 让出控制
    finally:  # 退出时恢复
        torch.Generator = original_generator  # 恢复 Generator
        DataLoader.__iter__ = original_iter  # 恢复迭代方法


class _DeviceBoundDataLoaderIterator:  # 在指定设备上下文中取数据的迭代器
    def __init__(self, iterator, device, torch_module):  # 初始化
        self._iterator = iterator  # 底层迭代器
        self._device = device  # 目标设备
        self._torch = torch_module  # torch 模块

    def __iter__(self):  # 返回自身
        return self  # 迭代器协议

    def __next__(self):  # 取下一个元素
        with self._torch.device(self._device):  # 在目标设备上下文下
            return next(self._iterator)  # 调用底层迭代器

    def __getattr__(self, name):  # 转发其他属性
        return getattr(self._iterator, name)  # 委托给底层迭代器


@contextmanager  # 上下文管理器
def _diffusion_policy_ema_patch():  # 兼容新旧 diffusers EMA API 的补丁
    """Bridge robomimic's diffusion policy to the current diffusers EMAModel API.

    robomimic's diffusion_policy.py (unreleased GitHub master, not the PyPI 0.3.0
    build) still targets the pre-0.31 diffusers EMA API: ``EMAModel(model=nets,
    power=...)``, ``ema.step(nets)``, and ``ema.averaged_model``. diffusers>=0.31
    replaced that with a parameters-based EMAModel that has no ``model=`` kwarg,
    no ``.averaged_model``, and a ``.step()`` that expects raw parameters, which
    raises ``EMAModel.__init__() missing 1 required positional argument:
    'parameters'`` when robomimic constructs it. This swaps in an adapter that
    keeps robomimic's expected attribute surface while delegating to the real
    diffusers EMAModel underneath.
    """
    try:  # 尝试导入扩散策略模块
        import robomimic.algo.diffusion_policy as diffusion_policy_module  # 扩散策略模块
    except ImportError:  # 模块不存在
        yield  # 直接让出，不做补丁
        return  # 返回

    original_ema_model = diffusion_policy_module.EMAModel  # 保存原始 EMAModel
    diffusion_policy_module.EMAModel = _LegacyEMAModelAdapter  # 替换为兼容适配器
    try:  # 进入上下文
        yield  # 让出控制
    finally:  # 退出时恢复
        diffusion_policy_module.EMAModel = original_ema_model  # 恢复原始类


class _LegacyEMAModelAdapter:  # 兼容旧 API 的 EMA 适配器
    """Old-API-shaped EMA wrapper (``model=``, ``.step(model)``, ``.averaged_model``)."""

    def __init__(self, model, power=0.75, **kwargs):  # 初始化适配器
        import copy  # 深拷贝工具

        from diffusers.training_utils import EMAModel as _DiffusersEMAModel  # 导入新版 EMA

        self.averaged_model = copy.deepcopy(model)  # 深拷贝一份平均模型
        self.averaged_model.requires_grad_(False)  # 平均模型不需要梯度
        self._ema = _DiffusersEMAModel(list(model.parameters()), power=power, **kwargs)  # 构造新版 EMA

    def step(self, model):  # 执行一步 EMA 更新
        self._ema.step(model.parameters())  # 用当前参数更新
        self._ema.copy_to(self.averaged_model.parameters())  # 拷贝回平均模型

@contextmanager  # 上下文管理器
def _obs_normalize_debug_patch():  # 观测归一化调试补丁
    """Print the exact shape mismatch for every failing modality in
    ObsUtils.normalize_dict before letting the original assertion fire."""
    import robomimic.utils.obs_utils as ObsUtils  # 观测工具模块

    original_normalize_dict = ObsUtils.normalize_dict  # 保存原始归一化函数

    def debug_normalize_dict(dict_, normalization_stats):  # 调试版归一化
        for m in dict_:  # 遍历各模态
            stats = normalization_stats.get(m) if normalization_stats else None  # 取该模态统计
            if stats is None:  # 无统计
                continue  # 跳过
            offset = stats["offset"]  # 偏移量
            o_num_dims = len(offset.shape)  # 偏移维度数
            value = dict_[m]  # 观测值
            actual_shape = getattr(value, "shape", None)  # 实际形状
            trailing = tuple(actual_shape[-o_num_dims:]) if actual_shape is not None else None  # 末尾维度
            expected = tuple(offset.shape)  # 期望形状
            if trailing != expected:  # 形状不匹配
                print(  # 打印诊断信息
                    f"[obs-debug] MISMATCH key={m!r} "  # 键名
                    f"full_obs_shape={tuple(actual_shape) if actual_shape is not None else None} "  # 完整形状
                    f"trailing_dims_compared={trailing} "  # 比较的末尾维度
                    f"expected_offset_shape={expected} "  # 期望偏移形状
                    f"(o_num_dims={o_num_dims}) "  # 维度数
                    f"dtype={getattr(value, 'dtype', None)}"  # 数据类型
                )
        return original_normalize_dict(dict_, normalization_stats)  # 调用原始归一化

    ObsUtils.normalize_dict = debug_normalize_dict  # 替换为调试版
    try:  # 进入上下文
        yield  # 让出控制
    finally:  # 退出时恢复
        ObsUtils.normalize_dict = original_normalize_dict  # 恢复原始函数

@contextmanager  # 上下文管理器
def _skip_visual_obs_normalization_patch():  # 跳过视觉观测归一化的补丁
    """robomimic normally never mean/std-normalizes rgb/depth observations
    via ObsUtils.normalize_dict -- process_obs's built-in /255 scaling is the
    only normalization images get. But algo.py's rollout path
    (_prepare_observation) calls normalize_dict BEFORE process_obs, while
    dataset.py's normalize_obs() computes the hdf5 stats AFTER calling
    process_obs_dict (i.e. on already channel-first, /255-scaled data). That
    ordering mismatch means normalize_dict's shape check can never
    reconcile raw live (H, W, C) rollout observations against the
    post-process_obs (C, H, W) stats -- transposing the live data to match
    normalize_dict just breaks the immediately-following process_obs call
    instead (which needs raw channel-last input to do its own transpose).
 
    Fix: exclude rgb/depth keys from what normalize_dict ever sees, so they
    pass through completely untouched into process_obs, which then handles
    them exactly as it does for training batches. Low-dim keys are
    unaffected and normalized as before.
    """
    import robomimic.utils.obs_utils as ObsUtils  # 观测工具模块

    original_normalize_dict = ObsUtils.normalize_dict  # 保存原始归一化函数

    def patched_normalize_dict(dict_, normalization_stats):  # 补丁版归一化
        visual_keys = {  # 收集视觉键
            k for k in dict_  # 遍历观测键
            if ObsUtils.key_is_obs_modality(key=k, obs_modality="rgb")  # 是 RGB 键
            or ObsUtils.key_is_obs_modality(key=k, obs_modality="depth")  # 或深度键
        }
        if not visual_keys:  # 没有视觉键
            return original_normalize_dict(dict_, normalization_stats)  # 直接调用原始函数

        non_visual = {k: v for k, v in dict_.items() if k not in visual_keys}  # 非视觉键子集
        filtered_stats = {  # 过滤后的统计
            k: v for k, v in (normalization_stats or {}).items()  # 遍历统计
            if k not in visual_keys  # 排除视觉键
        }
        normalized_non_visual = (  # 仅归一化非视觉键
            original_normalize_dict(non_visual, filtered_stats) if non_visual else {}  # 有非视觉键才处理
        )

        result = dict(dict_)  # 复制原始字典
        result.update(normalized_non_visual)  # 用归一化后的非视觉键覆盖
        return result  # 返回结果

    ObsUtils.normalize_dict = patched_normalize_dict  # 替换为补丁版
    try:  # 进入上下文
        yield  # 让出控制
    finally:  # 退出时恢复
        ObsUtils.normalize_dict = original_normalize_dict  # 恢复原始函数


@contextmanager  # 上下文管理器
def _checkpoint_saving_patch(*, enabled: bool, train_module):  # 控制 checkpoint 保存的补丁
    if enabled:  # 若允许保存
        yield  # 直接让出
        return  # 返回

    original_save_model = train_module.TrainUtils.save_model  # 保存原始保存函数
    original_copyfile = train_module.shutil.copyfile  # 保存原始复制函数

    def save_model_disabled(*args, **kwargs):  # 禁用保存的替代实现
        ckpt_path = kwargs.get("ckpt_path", "<unknown>")  # 取 checkpoint 路径
        print(f"[robomimic] checkpoint saving disabled, skipped {ckpt_path}")  # 打印跳过信息

    def copyfile_disabled(src, dst, *args, **kwargs):  # 禁用复制的替代实现
        if Path(src).name in {"last.pth", "model_latest.pth"}:  # 若是 checkpoint 文件
            return dst  # 跳过复制直接返回目标
        return original_copyfile(src, dst, *args, **kwargs)  # 其他文件照常复制

    train_module.TrainUtils.save_model = save_model_disabled  # 替换保存函数
    train_module.shutil.copyfile = copyfile_disabled  # 替换复制函数
    try:  # 进入上下文
        yield  # 让出控制
    finally:  # 退出时恢复
        train_module.TrainUtils.save_model = original_save_model  # 恢复保存函数
        train_module.shutil.copyfile = original_copyfile  # 恢复复制函数


def _expand(path: str | Path) -> Path:  # 展开并解析为绝对路径
    return Path(path).expanduser().resolve()  # 展开用户目录并解析


def _safe_name(text: str) -> str:  # 将文本转为文件安全名
    return text.strip().replace("/", "__").replace(":", "_")  # 去空白并替换斜杠与冒号


def _repo_short_name(repo_or_path: str) -> str:  # 取仓库或路径的短名
    p = Path(repo_or_path).expanduser()  # 展开路径
    if p.is_dir():  # 是本地目录
        return p.resolve().name  # 返回目录名
    return repo_or_path.split("/", 1)[1] if "/" in repo_or_path else repo_or_path  # 取斜杠后的部分


def _is_local_dir(value: str | None) -> bool:  # 判断是否为本地目录
    if value is None:  # 空值
        return False  # 否
    try:  # 尝试判断
        return Path(value).expanduser().is_dir()  # 是目录则 True
    except OSError:  # 路径异常
        return False  # 视为否


def _read_json(path: Path) -> dict[str, Any]:  # 读取 JSON 文件
    with path.open("r") as f:  # 打开文件
        return json.load(f)  # 解析并返回


def _obs_profile_from_sensors(value: Any) -> str | None:  # 将传感器类型映射为观测配置名
    if value is None:  # 空值
        return None  # 返回 None
    if isinstance(value, str):  # 字符串
        if value in {"state", "proprio", "lowdim", "low_dim"}:  # 低维类
            return "lowdim"  # 低维配置
        if value in {"camera", "cameras", "rgb", "vision"}:  # 视觉类
            return "cameras"  # 相机配置
    raise ValueError("sensors must be one of: state, proprio, cameras")  # 其他值报错


def _low_dim_selection_from_sensors(  # 根据传感器选择低维分组
    args: argparse.Namespace,  # 命令行参数
    obs_profile: str | None,  # 观测配置名
    default_sensors: str | None = None,  # 默认传感器
) -> str:
    sensors = args.sensors or default_sensors  # --sensors, else the dataset entry's default_sensors  # 优先命令行，其次默认
    if sensors in {"proprio", "cameras"}:  # 本体感知或相机
        return "proprio"  # 选择本体感知
    if sensors == "state":  # 状态
        return "state"  # 选择状态
    if obs_profile == "cameras":  # 相机配置
        return "proprio"  # 低维部分用本体感知
    return "all"  # 其他情况全部


def _camera_names_for_profile(  # 为相机配置选定相机名
    args: argparse.Namespace,  # 命令行参数
    configured_names: tuple[str, ...],  # 配置中的相机名
    obs_profile: str | None,  # 观测配置名
) -> tuple[str, ...] | None:
    if obs_profile != "cameras":  # 非相机配置
        return None  # 不需要相机名
    return (  # 依次回退
        _normalize_camera_names(args.cameras)  # 命令行相机
        or _normalize_camera_names(configured_names)  # 配置相机
        or default_camera_names()  # 默认相机
    )


def _normalize_camera_names(values: Any) -> tuple[str, ...]:  # 规范化相机名列表
    names: list[str] = []  # 结果列表
    for value in values or ():  # 遍历输入
        names.extend(part.strip() for part in str(value).split(",") if part.strip())  # 按逗号拆分并去空白
    return tuple(names)  # 转为元组


def _dataset_obs_profile(  # 确定数据集的观测配置名
    args: argparse.Namespace,  # 命令行参数
    raw: dict[str, Any],  # 注册表原始配置
    policy_preset: dict[str, Any] | None,  # 策略预设
) -> str | None:
    return (  # 按优先级依次回退
        args.obs_profile  # 命令行显式
        or _obs_profile_from_sensors(args.sensors)  # 由传感器推断
        or config_store.policy_obs_profile(policy_preset)  # 策略预设
        or _obs_profile_from_sensors(raw.get("default_sensors"))  # 数据集默认传感器
        or raw.get("obs_profile")  # 注册表配置
    )


def _legacy_architecture_name(config_name: str | None) -> str | None:  # 由旧配置名推断网络架构
    if config_name is None:  # 空值
        return None  # 返回 None
    stem = Path(config_name).stem  # 去扩展名
    if stem in {"bc_rnn", "bc_rnn_lowdim"}:  # RNN 配置
        return "rnn"  # 返回 rnn
    if stem in {"bc_transformer", "bc_transformer_lowdim"}:  # Transformer 配置
        return "transformer"  # 返回 transformer
    if stem in {"bc_mlp", "bc_mlp_lowdim", "bc_resnet", "bc_resnet_cameras"}:  # MLP 类配置
        return "mlp"  # 返回 mlp
    return None  # 其他 None


def _read_task_from_lerobot(root: Path) -> str:  # 从 LeRobot 环境配置读取任务名
    env_config = root / "meta" / "env_config.json"  # 环境配置路径
    if not env_config.is_file():  # 文件不存在
        raise FileNotFoundError(f"Missing LeRobot env config: {env_config}")  # 抛出错误
    task = _read_json(env_config).get("task")  # 读取任务字段
    if not task:  # 任务为空
        raise ValueError(f"{env_config} does not contain a non-empty 'task'")  # 抛出错误
    return str(task)  # 返回任务名


def _looks_like_lerobot_root(root: Path) -> bool:  # 判断目录是否像 LeRobot 数据集根
    return (root / "meta" / "env_config.json").is_file() and (  # 含环境配置
        root / "meta" / "action_layout.json"  # 且含动作布局
    ).is_file()


def _has_downloaded_videos(root: Path) -> bool:  # 判断视频是否已下载
    info_path = root / "meta" / "info.json"  # info.json 路径
    if not info_path.is_file():  # 文件不存在
        return True  # 保守认为无需下载

    features = _read_json(info_path).get("features", {})  # 读取特征描述
    if not any(item.get("dtype") == "video" for item in features.values()):  # 没有视频特征
        return True  # 视为已满足

    videos_dir = root / "videos"  # 视频目录
    return videos_dir.is_dir() and any(videos_dir.rglob("*.mp4"))  # 目录存在且含 mp4


def _find_existing_lerobot_root(datasets_root: Path, safe_repo: str) -> Path | None:  # 查找已存在的 LeRobot 根目录
    for candidate in sorted(datasets_root.glob(f"*/lerobot/{safe_repo}")):  # 遍历匹配目录
        if _looks_like_lerobot_root(candidate):  # 像有效数据集
            return candidate  # 返回
    return None  # 未找到


def _spec_from_args(  # 由命令行参数构建数据集规格
    args: argparse.Namespace,  # 命令行参数
    policy_preset: dict[str, Any] | None,  # 策略预设
) -> DatasetSpec | None:
    dataset_file = _dataset_file_path(args.dataset)  # 解析 HDF5 路径
    dataset_selector = args.dataset_name or (  # 数据集选择器
        args.dataset if dataset_file is None else None  # 非文件时使用 --dataset
    )
    if dataset_selector is None and args.repo_id is None:  # 既无选择器也无仓库 ID
        return None  # 无需准备数据集

    raw: dict[str, Any] = {}  # 注册表原始配置
    repo_id = args.repo_id  # 仓库 ID
    if dataset_selector is not None:  # 有选择器
        registry = _dataset_registry()  # 加载注册表
        if dataset_selector in registry:  # 命中注册表
            raw = dict(registry[dataset_selector])  # 复制配置
        elif repo_id is None and (  # 未给仓库 ID 且
            _is_local_dir(dataset_selector) or "/" in dataset_selector  # 是本地目录或含斜杠
        ):
            repo_id = dataset_selector  # 作为仓库 ID/路径
        elif repo_id is None:  # 仍未确定仓库 ID
            known = ", ".join(sorted(registry)) or "<empty registry>"  # 已知数据集列表
            raise KeyError(  # 抛出错误
                f"Unknown dataset '{dataset_selector}'. Known datasets: {known}. "  # 未知数据集
                "Pass a dataset alias, HDF5 path, Hugging Face repo id, local "  # 提示可接受的输入
                "LeRobot root, or set --repo-id."  # 或指定仓库 ID
            )
    if not raw:  # a repo id or folder outside the registry trains on state, like every registered set  # 注册表外默认用状态
        raw = {"default_sensors": "state"}  # 默认状态传感器

    if dataset_selector is not None and dataset_selector in _dataset_registry():  # 选择器在注册表中
        name = dataset_selector  # 用注册表键作为名称
    else:  # a repo id ("dexsuite/lift_franka_allegro") or a local folder: its last path part, made file-safe  # 取末尾路径名
        name = _safe_name(Path(str(repo_id or dataset_selector).rstrip("/")).name)  # 取末段并规范化
    return DatasetSpec(  # 构造数据集规格
        name=name,  # 名称
        repo_id=repo_id or raw.get("repo_id"),  # 仓库 ID
        task=args.task or raw.get("task"),  # 任务
        obs_yaml=args.obs or raw.get("obs_yaml"),  # 观测 YAML
        obs_profile=_dataset_obs_profile(args, raw, policy_preset),  # 观测配置名
        camera_names=tuple(str(name) for name in raw.get("camera_names") or ()),  # 相机名
        obs_exclude_keys=tuple(str(key) for key in raw.get("obs_exclude_keys", ())),  # 排除键
        h5_basename=args.h5_basename or raw.get("h5_basename"),  # HDF5 基名
        action_normalization=args.action_normalization  # 动作归一化
        or str(raw.get("action_normalization", "dataset")),  # 配置值或默认 dataset
        revision=args.revision or raw.get("revision"),  # 数据集版本
        no_images=_resolve_no_images(args, raw, policy_preset),  # 是否不存图像
        default_sensors=raw.get("default_sensors"),  # 默认传感器
    )


def _resolve_no_images(  # 判断是否跳过图像
    args: argparse.Namespace,  # 命令行参数
    dataset_spec: dict[str, Any],  # 数据集配置
    policy_preset: dict[str, Any] | None,  # 策略预设
) -> bool | None:
    if args.no_images:  # 命令行强制无图像
        return True  # 返回 True
    if args.sensors == "cameras":  # 使用相机
        return False  # 需要图像
    if args.sensors in {"state", "proprio"}:  # 状态/本体感知
        return True  # 不需要图像

    dataset_sensors = dataset_spec.get("default_sensors")  # 数据集默认传感器
    if dataset_sensors == "cameras":  # 数据集默认相机
        return False  # 需要图像
    if dataset_sensors in {"state", "proprio"}:  # 数据集默认状态
        return True  # 不需要图像

    if "no_images" in dataset_spec and dataset_spec["no_images"] is not None:  # 数据集显式设置
        return bool(dataset_spec["no_images"])  # 按其值
    policy_no_images = config_store.policy_no_images(policy_preset)  # 策略预设设置
    if policy_no_images is not None:  # 策略预设已指定
        return policy_no_images  # 返回该值
    return None  # 无法确定


def _download_or_reuse_lerobot(  # 下载或复用 LeRobot 数据集
    spec: DatasetSpec,  # 数据集规格
    datasets_root: Path,  # 数据集根目录
    *,  # 仅关键字参数
    include_videos: bool,  # 是否包含视频
    force_download: bool,  # 是否强制下载
    download_workers: int,  # 下载线程数
) -> tuple[Path, str]:  # 返回根目录与任务名
    if spec.repo_id is None:  # 缺少仓库 ID
        raise ValueError(  # 抛出错误
            "Dataset preparation requires a repo id or local LeRobot path. "  # 说明需要仓库 ID 或本地路径
            "Set DATASET_REGISTRY[dataset_name]['repo_id'] or pass --repo-id."  # 提示设置方式
        )

    if _is_local_dir(spec.repo_id):  # 仓库 ID 是本地目录
        local_root = _expand(spec.repo_id)  # 解析本地根目录
        if not _looks_like_lerobot_root(local_root):  # 不像 LeRobot 根
            raise FileNotFoundError(  # 抛出错误
                f"Local dataset does not look like a LeRobot root: {local_root}"  # 错误信息
            )
        task = spec.task or _read_task_from_lerobot(local_root)  # 任务名
        return local_root, task  # 直接复用本地目录

    safe_repo = _safe_name(spec.repo_id)  # 规范化仓库名
    existing_root = (  # 查找已存在目录
        _find_existing_lerobot_root(datasets_root, safe_repo)  # 全局查找
        if spec.task is None  # 任务未知时才全局查找
        else None  # 否则不查
    )
    if existing_root is not None:  # 已存在
        if include_videos and not _has_downloaded_videos(existing_root):  # 需要视频但未下载
            snapshot_download(  # 下载快照
                repo_id=spec.repo_id,  # 仓库 ID
                repo_type="dataset",  # 仓库类型数据集
                revision=spec.revision,  # 版本
                local_dir=str(existing_root),  # 本地目录
                force_download=force_download,  # 是否强制
                max_workers=download_workers,  # 并发数
            )
        task = _read_task_from_lerobot(existing_root)  # 读取任务名
        return existing_root, task  # 返回

    if spec.task is not None:  # 已知任务
        raw_root = datasets_root / spec.task / "lerobot" / safe_repo  # 任务下的原始目录
    else:  # 未知任务
        raw_root = datasets_root / "_downloads" / safe_repo  # 临时下载目录

    if raw_root.exists() and force_download:  # 强制下载且已存在
        shutil.rmtree(raw_root)  # 删除旧目录

    needs_download = not _looks_like_lerobot_root(raw_root) or (  # 判断是否需要下载
        include_videos and not _has_downloaded_videos(raw_root)  # 或需要视频但未下载
    )
    if needs_download:  # 需要下载
        raw_root.parent.mkdir(parents=True, exist_ok=True)  # 确保父目录
        snapshot_download(  # 下载快照
            repo_id=spec.repo_id,  # 仓库 ID
            repo_type="dataset",  # 类型数据集
            revision=spec.revision,  # 版本
            local_dir=str(raw_root),  # 本地目录
            force_download=force_download,  # 是否强制
            max_workers=download_workers,  # 并发数
            ignore_patterns=None if include_videos else ["videos/**"],  # 不需要视频时忽略视频
        )

    task = spec.task or _read_task_from_lerobot(raw_root)  # 读取任务名
    final_root = datasets_root / task / "lerobot" / safe_repo  # 最终目录
    if raw_root.resolve() != final_root.resolve():  # 需要移动
        final_root.parent.mkdir(parents=True, exist_ok=True)  # 确保父目录
        if final_root.exists():  # 目标已存在
            if force_download:  # 强制下载
                shutil.rmtree(final_root)  # 删除旧目标
            else:  # 否则
                return final_root, task  # 直接复用目标
        shutil.move(str(raw_root), str(final_root))  # 移动目录
        downloads = datasets_root / "_downloads"  # 临时下载目录
        if downloads.exists() and not any(downloads.iterdir()):  # 临时目录已空
            downloads.rmdir()  # 删除
    return final_root, task  # 返回最终目录与任务名


def prepare_dataset_from_registry(  # 从注册表准备数据集
    args: argparse.Namespace,  # 命令行参数
    policy_preset: dict[str, Any] | None,  # 策略预设
) -> PreparedDataset | None:
    spec = _spec_from_args(args, policy_preset)  # 构建数据集规格
    if spec is None:  # 无需准备
        return None  # 返回 None

    datasets_root = _expand(args.datasets_root)  # 数据集根目录
    no_images = bool(spec.no_images) or bool(args.no_images)  # 是否不存图像
    raw_root, task = _download_or_reuse_lerobot(  # 下载或复用数据集
        spec,  # 规格
        datasets_root,  # 根目录
        include_videos=not no_images,  # 需要图像才下载视频
        force_download=args.force_download,  # 是否强制下载
        download_workers=args.download_workers,  # 下载并发
    )

    task_root = datasets_root / task  # 任务根目录
    hdf5_dir = task_root / "hdf5"  # HDF5 目录
    configs_dir = task_root / "configs"  # 配置目录
    runs_dir = _expand(args.runs_root) / task  # 运行输出目录

    h5_basename = spec.h5_basename or _repo_short_name(spec.repo_id or spec.name)  # HDF5 基名
    hdf5_path = hdf5_dir / f"{h5_basename}.hdf5"  # HDF5 路径
    if args.force_convert or not hdf5_path.is_file():  # 强制转换或文件不存在
        needs_visual_reconvert = False  # 无需视觉重转
    else:  # 文件存在
        try:  # 尝试检查视觉观测
            needs_visual_reconvert = spec.obs_profile == "cameras" and not hdf5_has_visual_observations(hdf5_path)  # 相机配置却无视觉需重转
        except OSError:  # unreadable (an interrupted older conversion): convert again  # 文件不可读（旧转换中断）
            needs_visual_reconvert = True  # 重新转换
    if args.force_convert or not hdf5_path.is_file() or needs_visual_reconvert:  # 满足转换条件
        compression = None if args.compression == "none" else args.compression  # 解析压缩算法
        _converter_module().convert_lerobot_to_hdf5(  # 调用转换
            repo_or_root=str(raw_root),  # 原始根目录
            output_path=str(hdf5_dir),  # 输出目录
            split=args.split,  # 数据划分
            h5_basename=h5_basename,  # HDF5 基名
            video_backend=args.video_backend,  # 视频后端
            allow_fallback=args.allow_fallback,  # 是否允许回退
            read_workers=args.read_workers or (1 if spec.obs_profile == "cameras" else 8),  # 读取线程数
            block_size=args.block_size,  # 分块大小
            compression=compression,  # 压缩算法
            compression_opts=args.compression_opts if compression else None,  # 压缩选项
            no_images=no_images,  # 是否跳过图像
        )

    action_config_path = (  # 动作配置路径
        Path(args.action_config).expanduser().resolve()  # 命令行指定
        if args.action_config  # 若指定
        else hdf5_dir / "action_config.json"  # 否则用默认位置
    )
    if not action_config_path.is_file():  # 配置不存在
        raise FileNotFoundError(f"Missing action config: {action_config_path}")  # 抛出错误

    obs_yaml_path = resolve_observation_yaml(  # 解析观测 YAML
        hdf5_path=hdf5_path,  # HDF5 路径
        hdf5_dir=hdf5_dir,  # HDF5 目录
        obs_yaml=spec.obs_yaml,  # 显式 YAML
        obs_profile=spec.obs_profile,  # 观测配置名
        exclude_keys=spec.obs_exclude_keys,  # 排除键
        camera_names=_camera_names_for_profile(  # 相机名
            args, spec.camera_names, spec.obs_profile  # 参数与配置
        ),
        low_dim_selection=_low_dim_selection_from_sensors(args, spec.obs_profile, spec.default_sensors),  # 低维选择
        task=task,  # 任务名
    )
    return PreparedDataset(  # 构造已准备数据集信息
        key=spec.name,  # 键
        task=task,  # 任务
        task_root=task_root,  # 任务根
        raw_root=raw_root,  # 原始根
        hdf5_dir=hdf5_dir,  # HDF5 目录
        hdf5_path=hdf5_path,  # HDF5 路径
        action_config_path=action_config_path,  # 动作配置
        action_normalization=spec.action_normalization,  # 动作归一化
        obs_yaml_path=obs_yaml_path,  # 观测 YAML
        configs_dir=configs_dir,  # 配置目录
        runs_dir=runs_dir,  # 运行目录
    )


def prepared_from_hdf5(  # 直接从 HDF5 准备数据集
    args: argparse.Namespace,  # 命令行参数
    policy_preset: dict[str, Any] | None,  # 策略预设
) -> PreparedDataset | None:
    hdf5_path = _dataset_file_path(args.dataset)  # 解析 HDF5 路径
    if hdf5_path is None:  # 不是 HDF5
        return None  # 返回 None

    if not hdf5_path.is_file():  # 文件不存在
        raise FileNotFoundError(f"HDF5 dataset not found: {hdf5_path}")  # 抛出错误

    hdf5_dir = hdf5_path.parent  # HDF5 所在目录
    task_root = hdf5_dir.parent if hdf5_dir.name == "hdf5" else hdf5_dir  # 任务根目录
    task = args.task or task_root.name  # 任务名
    action_config_path = (  # 动作配置路径
        Path(args.action_config).expanduser().resolve()  # 命令行指定
        if args.action_config  # 若指定
        else hdf5_dir / "action_config.json"  # 默认位置
    )
    obs_profile = (  # 观测配置名
        args.obs_profile  # 命令行
        or _obs_profile_from_sensors(args.sensors)  # 由传感器推断
        or config_store.policy_obs_profile(policy_preset)  # 策略预设
    )
    obs_yaml_path = resolve_observation_yaml(  # 解析观测 YAML
        hdf5_path=hdf5_path,  # HDF5 路径
        hdf5_dir=hdf5_dir,  # HDF5 目录
        obs_yaml=args.obs,  # 显式 YAML
        obs_profile=obs_profile,  # 配置名
        camera_names=_camera_names_for_profile(args, (), obs_profile),  # 相机名
        low_dim_selection=_low_dim_selection_from_sensors(args, obs_profile),  # 低维选择
        task=task,  # 任务
    )
    return PreparedDataset(  # 构造已准备数据集信息
        key=args.dataset_name or hdf5_path.stem,  # 键
        task=task,  # 任务
        task_root=task_root,  # 任务根
        raw_root=None,  # 无原始目录
        hdf5_dir=hdf5_dir,  # HDF5 目录
        hdf5_path=hdf5_path,  # HDF5 路径
        action_config_path=action_config_path,  # 动作配置
        action_normalization=args.action_normalization or "dataset",  # 动作归一化
        obs_yaml_path=obs_yaml_path,  # 观测 YAML
        configs_dir=task_root / "configs",  # 配置目录
        runs_dir=_expand(args.runs_root) / task,  # 运行目录
    )


def _load_base_config(  # 加载基础 robomimic 配置
    args: argparse.Namespace,  # 命令行参数
    policy_preset: dict[str, Any] | None,  # 策略预设
):
    register_custom_algorithms()  # 注册自定义算法
    preset_algo_name = config_store.policy_algo_name(policy_preset)  # 预设算法名
    config_file = _config_file_path(args.config)  # 解析配置文件路径
    if config_file is not None:  # 使用外置配置文件
        ext_cfg = _read_json(config_file)  # 读取配置
        if preset_algo_name is not None and preset_algo_name != ext_cfg["algo_name"]:  # 算法冲突
            raise ValueError(  # 抛出错误
                f"Policy preset uses algo '{preset_algo_name}', but config uses "  # 预设算法
                f"algo '{ext_cfg['algo_name']}'."  # 配置算法
            )
        config = config_factory(ext_cfg["algo_name"])  # 按算法创建配置
        with config.values_unlocked():  # 解锁后更新
            config.update(ext_cfg)  # 合并外置配置
        return config  # 返回配置

    if (  # 算法参数与预设冲突检查
        args.algo is not None  # 指定了算法
        and preset_algo_name is not None  # 有预设算法
        and args.algo != preset_algo_name  # 两者不同
    ):
        raise ValueError(  # 抛出错误
            f"--algo {args.algo} conflicts with policy preset algo {preset_algo_name}."  # 冲突信息
        )

    algo_name = args.algo or preset_algo_name  # 确定算法名
    if algo_name is None:  # 未确定
        raise ValueError("--algo or --config preset is required")  # 抛出错误
    return config_factory(algo_name)  # 按算法创建配置


def _apply_presets_to_config(  # 将预设应用到配置
    config,  # 配置对象
    policy_preset: dict[str, Any] | None,  # 策略预设
    rollout_preset: dict[str, Any] | None,  # rollout 预设
) -> None:
    with config.values_unlocked():  # 解锁配置
        config_store.apply_preset_config(config, policy_preset)  # 应用策略预设
        config_store.apply_preset_config(config, rollout_preset)  # 应用 rollout 预设


def _apply_bc_architecture(config, args: argparse.Namespace) -> None:  # 应用 BC 网络架构
    if config.algo_name != "bc":  # 非 BC 算法
        return  # 返回

    architecture = (  # 确定架构
        args.architecture  # 命令行
        or _legacy_architecture_name(args.config)  # 由 config 推断
        or _legacy_architecture_name(args.policy_preset)  # 由策略预设推断
    )
    if architecture is None:  # 仍未确定
        if Path(str(args.config or "bc")).stem != "bc":  # 若为调优预设
            return  # a tuned preset (gmm_best, gaussian_best, ...) already says what it trains: keep it  # 保持预设
        architecture = "mlp"  # 默认 MLP
    with config.values_unlocked():  # 解锁配置
        config.algo.rnn.enabled = architecture == "rnn"  # 是否启用 RNN
        config.algo.transformer.enabled = architecture == "transformer"  # 是否启用 Transformer
        config.algo.gmm.enabled = architecture == "transformer"  # Transformer 使用 GMM 头

        if architecture == "mlp":  # MLP 架构
            config.train.seq_length = 1  # 序列长度 1
            config.train.frame_stack = 1  # 帧堆叠 1
            config.algo.actor_layer_dims = [1024, 1024]  # 两层隐藏层
        elif architecture == "rnn":  # RNN 架构
            config.train.seq_length = 10  # 序列长度 10
            config.train.frame_stack = 1  # 帧堆叠 1
            config.algo.actor_layer_dims = [1024, 1024]  # 两层隐藏层
            config.algo.rnn.horizon = 10  # RNN 视野 10
        elif architecture == "transformer":  # Transformer 架构
            config.train.seq_length = 1  # 序列长度 1
            config.train.frame_stack = 10  # 帧堆叠 10
            config.algo.actor_layer_dims = []  # 不使用 MLP 层
            config.algo.transformer.context_length = 10  # 上下文长度 10


def _apply_act_overrides(config, args: argparse.Namespace) -> None:  # 应用 ACT 算法覆盖参数
    if config.algo_name != "act":  # 非 ACT
        return  # 返回

    observation_horizon = args.obs_horizon or config.algo.horizon.observation_horizon  # 观测视野
    action_horizon = args.action_horizon or config.algo.horizon.action_horizon  # 动作视野

    with config.values_unlocked():  # 解锁配置
        config.algo.horizon.observation_horizon = int(observation_horizon)  # 写入观测视野
        config.algo.horizon.action_horizon = int(action_horizon)  # 写入动作视野
        config.train.frame_stack = int(observation_horizon)  # 帧堆叠等于观测视野
        config.train.seq_length = int(action_horizon)  # 序列长度等于动作视野
        config.train.hdf5_load_next_obs = False  # ACT 不需要下一观测
        config.train.dataset_keys = ["actions"]  # 仅使用动作键

        if args.act_embed_dim is not None:  # 指定嵌入维度
            config.algo.transformer.embed_dim = args.act_embed_dim  # 写入嵌入维度
        if args.act_num_layers is not None:  # 指定层数
            config.algo.transformer.num_layers = args.act_num_layers  # 写入层数
        if args.act_num_heads is not None:  # 指定注意力头数
            config.algo.transformer.num_heads = args.act_num_heads  # 写入头数
        if args.act_dropout is not None:  # 指定 dropout
            config.algo.transformer.emb_dropout = args.act_dropout  # 嵌入 dropout
            config.algo.transformer.attn_dropout = args.act_dropout  # 注意力 dropout
            config.algo.transformer.block_output_dropout = args.act_dropout  # 块输出 dropout
        if args.act_lr is not None:  # 指定学习率
            config.algo.optim_params.policy.learning_rate.initial = args.act_lr  # 写入策略学习率

    _validate_act_config(config)  # 校验 ACT 配置

def _apply_diffusion_overrides(config, args: argparse.Namespace) -> None:  # 应用扩散策略覆盖参数
    if config.algo_name != "diffusion_policy":  # 非扩散策略
        return  # 返回

    with config.values_unlocked():  # 解锁配置
        if getattr(args, "obs_horizon", None) is not None:  # 指定观测视野
            config.algo.horizon.observation_horizon = int(args.obs_horizon)  # 写入观测视野
            config.train.frame_stack = int(args.obs_horizon)  # 帧堆叠
        if getattr(args, "action_horizon", None) is not None:  # 指定动作视野
            config.algo.horizon.action_horizon = int(args.action_horizon)  # 写入动作视野
        if getattr(args, "diffusion_prediction_horizon", None) is not None:  # 指定预测视野
            config.algo.horizon.prediction_horizon = int(args.diffusion_prediction_horizon)  # 写入预测视野
            config.train.seq_length = int(args.diffusion_prediction_horizon)  # 序列长度


def _validate_act_config(config) -> None:  # 校验 ACT 配置一致性
    observation_horizon = int(config.algo.horizon.observation_horizon)  # 观测视野
    action_horizon = int(config.algo.horizon.action_horizon)  # 动作视野
    if int(config.train.frame_stack) != observation_horizon:  # 帧堆叠与观测视野不一致
        raise ValueError(  # 抛出错误
            "ACT requires train.frame_stack to match algo.horizon.observation_horizon."  # 错误信息
        )
    if int(config.train.seq_length) != action_horizon:  # 序列长度与动作视野不一致
        raise ValueError(  # 抛出错误
            "ACT requires train.seq_length to match algo.horizon.action_horizon."  # 错误信息
        )
    if config.train.hdf5_load_next_obs:  # 仍加载下一观测
        raise ValueError(  # 抛出错误
            "ACT does not use next observations. Set hdf5_load_next_obs=false."  # 错误信息
        )
    if "actions" not in config.train.dataset_keys:  # 缺少动作键
        raise ValueError("ACT requires actions in train.dataset_keys.")  # 抛出错误
    embed_dim = int(config.algo.transformer.embed_dim)  # 嵌入维度
    num_heads = int(config.algo.transformer.num_heads)  # 注意力头数
    if embed_dim % num_heads != 0:  # 不能整除
        raise ValueError("ACT transformer embed_dim must be divisible by num_heads.")  # 抛出错误


def _set_config_child(parent, key: str, value: Any) -> None:  # 兼容字典/对象的字段设置
    if isinstance(parent, dict):  # 是字典
        parent[key] = value  # 按下标设置
    else:  # 是对象
        setattr(parent, key, value)  # 按属性设置


def _apply_sensor_encoder_overrides(config, args: argparse.Namespace) -> None:  # 应用视觉编码器设置
    if args.sensors != "cameras":  # 非相机模式
        return  # 返回

    backbone = args.backbone or "ResNet18Conv"  # 视觉骨干网络
    crop_size = int(args.crop_size)  # 裁剪尺寸

    with config.values_unlocked():  # 解锁配置
        encoder = config.observation.encoder.rgb  # RGB 编码器配置
        encoder.core_class = "VisualCore"  # 核心类
        _set_config_child(encoder.core_kwargs, "feature_dimension", 64)  # 特征维度 64
        _set_config_child(encoder.core_kwargs, "backbone_class", backbone)  # 骨干类
        _set_config_child(  # 骨干参数
            encoder.core_kwargs,  # 核心参数
            "backbone_kwargs",  # 骨干参数键
            {"pretrained": bool(args.pretrained), "input_coord_conv": False},  # 是否预训练与坐标卷积
        )
        _set_config_child(encoder.core_kwargs, "pool_class", "SpatialSoftmax")  # 池化类
        _set_config_child(  # 池化参数
            encoder.core_kwargs,  # 核心参数
            "pool_kwargs",  # 池化参数键
            {
                "num_kp": 32,  # 关键点数量
                "learnable_temperature": False,  # 温度不可学习
                "temperature": 1.0,  # 温度值
                "noise_std": 0.0,  # 噪声标准差
            },
        )
        encoder.obs_randomizer_class = "CropRandomizer"  # 观测随机裁剪类
        _set_config_child(encoder.obs_randomizer_kwargs, "crop_height", crop_size)  # 裁剪高度
        _set_config_child(encoder.obs_randomizer_kwargs, "crop_width", crop_size)  # 裁剪宽度
        _set_config_child(encoder.obs_randomizer_kwargs, "num_crops", 1)  # 裁剪数量 1
        _set_config_child(encoder.obs_randomizer_kwargs, "pos_enc", False)  # 位置编码关闭


def _apply_prepared_dataset_to_config(  # 将已准备数据集信息应用到配置
    config,  # 配置对象
    prepared: PreparedDataset | None,  # 已准备数据集
    args: argparse.Namespace,  # 命令行参数
) -> Path | None:  # 返回生成的配置路径
    apply_dataset_config = prepared is not None and (  # 是否应用数据集配置
        args.config is None or _config_is_preset(args) or args.apply_dataset_config  # 无配置或预设或显式要求
    )

    generated_config_path = None  # 生成的配置路径
    with config.unlocked():  # 解锁配置
        if prepared is not None:  # 有已准备数据集
            config.train.data = [{"path": str(prepared.hdf5_path)}]  # 设置训练数据路径
            config.train.output_dir = str(prepared.runs_dir)  # 设置输出目录
        else:  # 无
            hdf5_path = _dataset_file_path(args.dataset)  # 尝试解析 HDF5
            if hdf5_path is not None:  # 是 HDF5
                config.train.data = [{"path": str(hdf5_path)}]  # 设置数据路径

        if args.name is not None:  # 指定实验名
            config.experiment.name = args.name  # 写入实验名
        elif prepared is not None and (args.config is None or _config_is_preset(args)):  # 自动命名
            config.experiment.name = (  # 数据集键加算法名
                f"{prepared.key}_{args.policy_preset or config.algo_name}"  # 组合名称
            )

        if args.output_dir is not None:  # 指定输出目录
            config.train.output_dir = str(_expand(args.output_dir))  # 写入绝对路径

        if apply_dataset_config:  # 应用数据集配置
            if not prepared.action_config_path.is_file():  # 动作配置缺失
                raise FileNotFoundError(  # 抛出错误
                    f"Missing action config: {prepared.action_config_path}"  # 错误信息
                )
            if prepared.obs_yaml_path is None:  # 观测 YAML 缺失
                raise ValueError(  # 抛出错误
                    "No obs YAML was resolved. Pass --obs, --obs-profile, or add "  # 说明原因
                    "'obs_yaml' / 'obs_profile' to config/datasets.yaml."  # 提示配置方式
                )

            action_keys, action_config = (  # 构建动作设置
                _config_module().build_action_settings_from_json(  # 从 JSON 构建
                    str(prepared.action_config_path),  # 动作配置路径
                    action_normalization=prepared.action_normalization,  # 归一化方式
                )
            )
            config.train.action_keys = action_keys  # 写入动作键
            config.train.action_config = action_config  # 写入动作配置
            _config_module().apply_observation_yaml(config, str(prepared.obs_yaml_path))  # 应用观测 YAML
            config.train.hdf5_cache_mode = (  # 缓存模式
                None if any("/" in key for key in action_keys) else "low_dim"  # 分量动作时关闭缓存
            )
            config.train.hdf5_use_swmr = True  # 启用 SWMR 读取

    if prepared is not None:  # 有已准备数据集
        prepared.configs_dir.mkdir(parents=True, exist_ok=True)  # 确保配置目录
        filename = args.config_name or f"{config.experiment.name}.json"  # 配置文件名
        generated_config_path = prepared.configs_dir / filename  # 生成路径
        with generated_config_path.open("w") as f:  # 打开写出
            json.dump(config, f, indent=4)  # 缩进 4 写出配置

        if prepared.obs_yaml_path is not None:  # 有观测 YAML
            _config_module().enforce_obs_keys(  # 校验观测键
                str(prepared.hdf5_path),  # HDF5 路径
                str(prepared.obs_yaml_path),  # 观测 YAML
                strict=args.strict_obs_keys,  # 是否严格
            )
        if apply_dataset_config:  # 应用了数据集配置
            _config_module().enforce_action_keys(  # 校验动作键
                str(prepared.hdf5_path),  # HDF5 路径
                list(config.train.action_keys),  # 动作键
                strict=args.strict_action_keys,  # 是否严格
            )

    return generated_config_path  # 返回生成路径


def _apply_debug_overrides(config):  # 应用调试用的小规模参数
    with config.values_unlocked():  # 解锁配置
        config.experiment.epoch_every_n_steps = 3  # 每 3 步记录 epoch
        config.experiment.validation_epoch_every_n_steps = 3  # 每 3 步验证
        config.train.num_epochs = 2  # 训练 2 轮
        config.experiment.rollout.rate = 1  # 每 1 步 rollout
        config.experiment.rollout.n = 2  # 每次 rollout 2 条
        config.experiment.rollout.horizon = 10  # rollout 视界 10


def _apply_run_overrides(config, args: argparse.Namespace) -> None:  # 应用训练运行参数覆盖
    with config.values_unlocked():  # 解锁配置
        if getattr(args, "num_epochs", None) is not None:  # 指定训练轮数
            config.train.num_epochs = int(args.num_epochs)  # 写入
        if getattr(args, "batch_size", None) is not None:  # 指定批大小
            config.train.batch_size = int(args.batch_size)  # 写入
        if getattr(args, "epoch_every_n_steps", None) is not None:  # 指定 epoch 步间隔
            config.experiment.epoch_every_n_steps = int(args.epoch_every_n_steps)  # 写入
        if getattr(args, "validation_epoch_every_n_steps", None) is not None:  # 指定验证间隔
            config.experiment.validation_epoch_every_n_steps = int(  # 写入
                args.validation_epoch_every_n_steps,  # 验证间隔
            )
        if getattr(args, "hdf5_cache_mode", None) is not None:  # 指定缓存模式
            config.train.hdf5_cache_mode = (  # 写入
                None if args.hdf5_cache_mode == "none" else args.hdf5_cache_mode  # none 转为 None
            )
        if getattr(args, "hdf5_normalize_obs", None) is not None:  # 指定观测归一化
            config.train.hdf5_normalize_obs = bool(args.hdf5_normalize_obs)  # 写入布尔
        if getattr(args, "train_dataset_keys", None) is not None:  # 指定数据集键
            config.train.dataset_keys = list(args.train_dataset_keys)  # 写入列表
        if getattr(args, "lr", None) is not None:  # 指定学习率
            config.algo.optim_params.policy.learning_rate.initial = float(args.lr)  # 写入
        if getattr(args, "bc_gaussian", None) and getattr(args, "bc_gmm", None):  # 同时指定高斯与 GMM
            raise ValueError("--bc-gaussian and --bc-gmm are mutually exclusive.")  # 互斥报错
        if getattr(args, "bc_gaussian", None) is not None and config.algo_name == "bc":  # 指定高斯头
            config.algo.gaussian.enabled = bool(args.bc_gaussian)  # 写入开关
            if args.bc_gaussian:  # 启用高斯
                config.algo.gmm.enabled = False  # 关闭 GMM
                config.algo.vae.enabled = False  # 关闭 VAE
        if getattr(args, "bc_gmm", None) is not None and config.algo_name == "bc":  # 指定 GMM 头
            config.algo.gmm.enabled = bool(args.bc_gmm)  # 写入开关
            if args.bc_gmm:  # 启用 GMM
                config.algo.gaussian.enabled = False  # 关闭高斯
                config.algo.vae.enabled = False  # 关闭 VAE
        if getattr(args, "save_models", None) is not None:  # 指定保存模型
            config.experiment.save.enabled = bool(args.save_models)  # 写入
        if getattr(args, "render_video", None) is not None:  # 指定渲染视频
            config.experiment.render_video = bool(args.render_video)  # 写入
        if getattr(args, "video_skip", None) is not None:  # 指定视频跳帧
            config.experiment.video_skip = int(args.video_skip)  # 写入
        if getattr(args, "rollout_enabled", None) is not None:  # 指定启用 rollout
            config.experiment.rollout.enabled = bool(args.rollout_enabled)  # 写入
        if getattr(args, "rollout_n", None) is not None:  # 指定 rollout 次数
            config.experiment.rollout.n = int(args.rollout_n)  # 写入
        if getattr(args, "rollout_horizon", None) is not None:  # 指定 rollout 视界
            config.experiment.rollout.horizon = int(args.rollout_horizon)  # 写入
        if getattr(args, "rollout_rate", None) is not None:  # 指定 rollout 频率
            config.experiment.rollout.rate = int(args.rollout_rate)  # 写入
        if getattr(args, "rollout_warmstart", None) is not None:  # 指定 rollout 预热
            config.experiment.rollout.warmstart = int(args.rollout_warmstart)  # 写入
        if getattr(args, "rollout_terminate_on_success", None) is not None:  # 指定成功即终止
            config.experiment.rollout.terminate_on_success = bool(  # 写入
                args.rollout_terminate_on_success,  # 开关值
            )
        if getattr(args, "seed", None) is not None:  # 指定随机种子
            config.train.seed = int(args.seed)  # 写入
        if getattr(args, "wandb", False):  # 启用 wandb
            config.experiment.logging.log_wandb = True  # 开启日志
        if getattr(args, "wandb_project", None) is not None:  # 指定 wandb 项目
            config.experiment.logging.wandb_proj_name = str(args.wandb_project)  # 写入


def build_config(  # 构建最终 robomimic 配置
    args: argparse.Namespace,  # 命令行参数
    prepared: PreparedDataset | None,  # 已准备数据集
    policy_preset: dict[str, Any] | None,  # 策略预设
    rollout_preset: dict[str, Any] | None,  # rollout 预设
):
    config = _load_base_config(args, policy_preset)  # 加载基础配置
    _apply_presets_to_config(config, policy_preset, rollout_preset)  # 应用预设
    _apply_bc_architecture(config, args)  # 应用 BC 架构
    _apply_act_overrides(config, args)  # 应用 ACT 覆盖
    _apply_diffusion_overrides(config, args)  # 应用扩散覆盖
    _apply_sensor_encoder_overrides(config, args)  # 应用视觉编码器
    generated_config_path = _apply_prepared_dataset_to_config(config, prepared, args)  # 应用数据集配置
    _apply_run_overrides(config, args)  # 应用运行参数

    if args.debug:  # 调试模式
        _apply_debug_overrides(config)  # 应用调试参数

    if generated_config_path is not None:  # 有生成配置路径
        with generated_config_path.open("w") as f:  # 打开写出
            json.dump(config, f, indent=4)  # 缩进 4 写出

    config.lock()  # 锁定配置
    return config, generated_config_path  # 返回配置与生成路径


def parse_args() -> argparse.Namespace:  # 解析命令行参数
    parser = argparse.ArgumentParser(  # 创建参数解析器
        description="Prepare a DexSuite LeRobot dataset and train a robomimic policy.",  # 描述
    )

    # Upstream robomimic train arguments.  # 以下为上游 robomimic 训练参数
    parser.add_argument(  # 添加 --config 参数
        "--config",  # 参数名
        type=str,  # 字符串类型
        default=None,  # 默认空
        help="Policy recipe name, such as bc or diffusion, or raw robomimic JSON.",  # 帮助：策略配方或 JSON
    )
    parser.add_argument("--algo", type=str, default=None)  # 算法名
    parser.add_argument(  # 添加隐藏的策略预设参数
        "--policy-preset", type=str, default=None, help=argparse.SUPPRESS  # 策略预设（隐藏）
    )
    parser.add_argument("--rollout-preset", "--rollout", type=str, default=None)  # rollout 预设别名
    parser.add_argument("--name", type=str, default=None)  # 实验名
    parser.add_argument(  # 添加 --dataset 参数
        "--dataset",  # 参数名
        type=str,  # 字符串
        default=None,  # 默认空
        help="Dataset alias, Hugging Face repo id, local LeRobot root, or HDF5 path.",  # 帮助：数据集标识
    )
    parser.add_argument(  # 添加 --architecture 参数
        "--architecture",  # 参数名
        choices=["mlp", "rnn", "transformer"],  # 可选架构
        default=None,  # 默认空
        help="BC policy architecture. Defaults to mlp for --config bc.",  # 帮助：默认 mlp
    )
    parser.add_argument(  # 添加 --sensors 参数
        "--sensors",  # 参数名
        choices=["state", "proprio", "cameras"],  # 可选传感器
        default=None,  # 默认空
        help=(  # 帮助文本
            "Observation source. State uses the task low-dimensional profile, "  # 状态用任务低维配置
            "proprio uses robot keys, cameras adds RGB plus robot proprio."  # 本体感知用机器人键，相机加 RGB
        ),
    )
    parser.add_argument(  # 添加 --cameras 参数
        "--cameras",  # 参数名
        nargs="*",  # 接受零个或多个值
        default=None,  # 默认空
        help="Camera names to include when --sensors cameras is used.",  # 帮助：相机名
    )
    parser.add_argument(  # 添加 --backbone 参数
        "--backbone",  # 参数名
        default=None,  # 默认空
        help="Visual backbone class for camera policies, for example ResNet18Conv.",  # 帮助：视觉骨干
    )
    parser.add_argument(  # 添加 --crop-size 参数
        "--crop-size",  # 参数名
        type=int,  # 整数
        default=196,  # 默认 196
        help=(  # 帮助文本
            "CropRandomizer crop height/width in pixels, for --sensors "  # 裁剪高宽像素
            "cameras. Default 196 = the paper's image runs on DexSuite's "  # 默认 196
            "224x224 renders (~87%%). robomimic's own 76px default was tuned "  # 约占 87%
            "for 84x84 images and would discard ~2/3 of a DexSuite frame."  # 说明默认值来源
        ),
    )

    parser.add_argument(  # 添加 --pretrained 开关
        "--pretrained",  # 参数名
        action=argparse.BooleanOptionalAction,  # 布尔开关（支持 --no-pretrained）
        default=False,  # 默认关闭
        help="Use pretrained visual backbone weights when supported.",  # 帮助：预训练权重
    )
    parser.add_argument(  # 添加 --obs-horizon 参数
        "--obs-horizon",  # 参数名
        type=int,  # 整数
        default=None,  # 默认空
        help="ACT observation horizon. Also sets train.frame_stack.",  # 帮助：观测视野
    )
    parser.add_argument(  # 添加 --action-horizon 参数
        "--action-horizon",  # 参数名
        "--chunk-size",  # 别名
        type=int,  # 整数
        default=None,  # 默认空
        help="ACT action chunk horizon. Also sets train.seq_length.",  # 帮助：动作视野
    )
    parser.add_argument(  # 添加扩散预测视野参数
        "--diffusion-prediction-horizon",  # 参数名
        type=int,  # 整数
        default=None,  # 默认空
        help="Diffusion policy prediction_horizon override.",  # 帮助：预测视野
    )
    parser.add_argument(  # 添加 ACT 嵌入维度参数
        "--act-embed-dim",  # 参数名
        type=int,  # 整数
        default=None,  # 默认空
        help="ACT transformer embedding dimension.",  # 帮助：嵌入维度
    )
    parser.add_argument(  # 添加 ACT 层数参数
        "--act-num-layers",  # 参数名
        type=int,  # 整数
        default=None,  # 默认空
        help="ACT transformer layer count.",  # 帮助：层数
    )
    parser.add_argument(  # 添加 ACT 注意力头数参数
        "--act-num-heads",  # 参数名
        type=int,  # 整数
        default=None,  # 默认空
        help="ACT transformer attention head count.",  # 帮助：头数
    )
    parser.add_argument(  # 添加 ACT dropout 参数
        "--act-dropout",  # 参数名
        type=float,  # 浮点
        default=None,  # 默认空
        help="ACT transformer dropout for embedding, attention, and block output.",  # 帮助：dropout
    )
    parser.add_argument(  # 添加 ACT 学习率参数
        "--act-lr",  # 参数名
        type=float,  # 浮点
        default=None,  # 默认空
        help="ACT policy optimizer learning rate.",  # 帮助：学习率
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for robomimic config.")  # 随机种子
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")  # 启用 wandb
    parser.add_argument("--wandb-project", type=str, default=None, help="WandB project name.")  # wandb 项目
    parser.add_argument("--debug", action="store_true")  # 调试模式
    parser.add_argument("--resume", action="store_true")  # 断点续训
    parser.add_argument("--num-epochs", type=int, default=None)  # 训练轮数
    parser.add_argument("--batch-size", type=int, default=None)  # 批大小
    parser.add_argument("--epoch-every-n-steps", type=int, default=None)  # epoch 记录间隔
    parser.add_argument("--validation-epoch-every-n-steps", type=int, default=None)  # 验证间隔
    parser.add_argument(  # 添加 HDF5 缓存模式参数
        "--hdf5-cache-mode",  # 参数名
        choices=["all", "low_dim", "none"],  # 可选模式
        default=None,  # 默认空
    )
    parser.add_argument(  # 添加观测归一化开关
        "--hdf5-normalize-obs",  # 参数名
        action=argparse.BooleanOptionalAction,  # 布尔开关
        default=None,  # 默认空
    )
    parser.add_argument("--train-dataset-keys", nargs="+", default=None)  # 数据集键
    parser.add_argument("--lr", type=float, default=None)  # 学习率
    parser.add_argument(  # 添加 BC 高斯头开关
        "--bc-gaussian",  # 参数名
        action=argparse.BooleanOptionalAction,  # 布尔开关
        default=None,  # 默认空
    )
    parser.add_argument(  # 添加 BC GMM 头开关
        "--bc-gmm",  # 参数名
        action=argparse.BooleanOptionalAction,  # 布尔开关
        default=None,  # 默认空
        help=(  # 帮助文本
            "Use a GMM policy head for BC instead of a unimodal Gaussian. "  # 使用 GMM 头
            "Works with any --architecture (mlp, rnn, transformer). "  # 兼容各架构
            "Mutually exclusive with --bc-gaussian."  # 与高斯互斥
        ),
    )
    parser.add_argument(  # 添加保存模型开关
        "--save-models",  # 参数名
        action=argparse.BooleanOptionalAction,  # 布尔开关
        default=None,  # 默认空
    )
    parser.add_argument(  # 添加渲染视频开关
        "--render-video",  # 参数名
        action=argparse.BooleanOptionalAction,  # 布尔开关
        default=None,  # 默认空
    )
    parser.add_argument("--video-skip", type=int, default=None)  # 视频跳帧
    parser.add_argument(  # 添加 rollout 启用开关
        "--rollout-enabled",  # 参数名
        action=argparse.BooleanOptionalAction,  # 布尔开关
        default=None,  # 默认空
    )
    parser.add_argument("--rollout-n", type=int, default=None)  # rollout 次数
    parser.add_argument("--rollout-horizon", type=int, default=None)  # rollout 视界
    parser.add_argument("--rollout-rate", type=int, default=None)  # rollout 频率
    parser.add_argument("--rollout-warmstart", type=int, default=None)  # rollout 预热
    parser.add_argument(  # 添加成功即终止开关
        "--rollout-terminate-on-success",  # 参数名
        action=argparse.BooleanOptionalAction,  # 布尔开关
        default=None,  # 默认空
    )

    # Dataset registry / loading arguments.  # 以下为数据集注册/加载参数
    parser.add_argument("--dataset-name", type=str, default=None)  # 数据集名
    parser.add_argument("--repo-id", type=str, default=None)  # 仓库 ID
    parser.add_argument("--task", type=str, default=None)  # 任务名
    parser.add_argument("--datasets-root", type=str, default="datasets")  # 数据集根目录
    parser.add_argument(  # 添加运行根目录参数
        "--runs-root",  # 参数名
        type=str,  # 字符串
        default="runs/imitation_learning/robomimic",  # 默认路径
        help="Root directory for robomimic training outputs.",  # 帮助：训练输出根目录
    )
    parser.add_argument("--revision", type=str, default=None)  # 数据集版本
    parser.add_argument("--download-workers", type=int, default=16)  # 下载并发数
    parser.add_argument("--force-download", action="store_true")  # 强制下载

    # Conversion arguments.  # 以下为转换参数
    parser.add_argument("--split", default="train")  # 数据划分
    parser.add_argument("--h5-basename", type=str, default=None)  # HDF5 基名
    parser.add_argument(  # 添加视频后端参数
        "--video-backend",  # 参数名
        default="auto",  # 默认自动
        choices=["auto", "pyav", "video_reader", "decord"],  # 可选后端
    )
    parser.add_argument("--no-fallback", dest="allow_fallback", action="store_false")  # 禁用后端回退
    parser.add_argument("--no-images", "--no_image", action="store_true")  # 不保存图像
    parser.add_argument(  # 添加读取线程数参数
        "--read-workers",  # 参数名
        type=int,  # 整数
        default=None,  # 默认空
        help="Parallel readers for the LeRobot to HDF5 conversion. Default 1 when camera videos are decoded "  # 帮助：转换读取线程
        "(the video decoder is not thread safe), 8 otherwise.",  # 视频解码非线程安全时默认 1
    )
    parser.add_argument("--block-size", type=int, default=128)  # 分块大小
    parser.add_argument("--compression", default="none", choices=["none", "gzip"])  # 压缩算法
    parser.add_argument("--compression-opts", type=int, default=4)  # 压缩选项
    parser.add_argument("--force-convert", action="store_true")  # 强制重新转换

    # Config generation arguments.  # 以下为配置生成参数
    parser.add_argument("--obs", type=str, default=None)  # 观测 YAML
    parser.add_argument("--obs-profile", choices=["lowdim", "cameras"], default=None)  # 观测配置名
    parser.add_argument("--action-config", type=str, default=None)  # 动作配置路径
    parser.add_argument(  # 添加动作归一化参数
        "--action-normalization",  # 参数名
        choices=["dataset", "none", "min_max", "gaussian"],  # 可选归一化方式
        default=None,  # 默认空
        help="Override dataset action normalization when building robomimic config.",  # 帮助：动作归一化覆盖
    )
    parser.add_argument("--config-name", type=str, default=None)  # 配置文件名
    parser.add_argument("--output-dir", type=str, default=None)  # 输出目录
    parser.add_argument(  # 添加应用数据集配置开关
        "--apply-dataset-config",  # 参数名
        action="store_true",  # 布尔开关
        help="Also merge action_config.json and obs YAML when --config is supplied.",  # 帮助：合并数据集配置
    )
    parser.add_argument("--strict-obs-keys", action="store_true")  # 严格观测键校验
    parser.add_argument("--strict-action-keys", action="store_true")  # 严格动作键校验
    parser.add_argument(  # 添加列出数据集开关
        "--list-datasets",  # 参数名
        action="store_true",  # 布尔开关
        help="Print dataset aliases from config/datasets.yaml and exit.",  # 帮助：列出数据集
    )
    parser.add_argument(  # 添加列出策略预设开关
        "--list-policy-presets",  # 参数名
        action="store_true",  # 布尔开关
        help="Print policy preset names and exit.",  # 帮助：列出策略预设
    )
    parser.add_argument(  # 添加列出 rollout 预设开关
        "--list-rollout-presets",  # 参数名
        action="store_true",  # 布尔开关
        help="Print rollout preset names and exit.",  # 帮助：列出 rollout 预设
    )
    parser.add_argument(  # 添加仅准备开关
        "--prepare-only",  # 参数名
        action="store_true",  # 布尔开关
        help="Prepare dataset and generated config, then exit before training.",  # 帮助：仅准备不训练
    )

    return parser.parse_args()  # 解析并返回参数


def main(args: argparse.Namespace) -> None:  # 主入口
    if args.list_datasets:  # 列出数据集
        for key, spec in sorted(_dataset_registry().items()):  # 遍历注册表
            repo = spec.get("repo_id", "<no repo>")  # 仓库 ID
            task = spec.get("task", "<no task>")  # 任务名
            print(f"{key}: {repo} ({task})")  # 打印一行
        return  # 结束
    if args.list_policy_presets:  # 列出策略预设
        for key in config_store.list_policy_presets():  # 遍历预设
            print(  # 打印摘要
                config_store.preset_summary(key, config_store.load_policy_preset(key))  # 预设摘要
            )
        return  # 结束
    if args.list_rollout_presets:  # 列出 rollout 预设
        for key in config_store.list_rollout_presets():  # 遍历预设
            print(  # 打印摘要
                config_store.preset_summary(key, config_store.load_rollout_preset(key))  # 预设摘要
            )
        return  # 结束

    policy_preset = _load_policy_preset(args)  # 加载策略预设
    rollout_preset = _load_rollout_preset(args)  # 加载 rollout 预设

    prepared = prepare_dataset_from_registry(args, policy_preset)  # 准备数据集
    if (  # 若注册表方式未准备但给了 HDF5 数据集
        prepared is None  # 未准备
        and (args.dataset is not None)  # 给了数据集
        and (  # 且
            args.config is None or _config_is_preset(args) or args.apply_dataset_config  # 无配置或预设或显式要求
        )
    ):
        prepared = prepared_from_hdf5(args, policy_preset)  # 直接从 HDF5 准备

    config, generated_config_path = build_config(  # 构建配置
        args,  # 参数
        prepared,  # 已准备数据集
        policy_preset,  # 策略预设
        rollout_preset,  # rollout 预设
    )

    if prepared is not None:  # 有已准备数据集
        if args.policy_preset is not None:  # 有策略预设
            print(f"[preset] policy: {args.policy_preset}")  # 打印策略预设
        if args.rollout_preset is not None:  # 有 rollout 预设
            print(f"[preset] rollout: {args.rollout_preset}")  # 打印 rollout 预设
        print(f"[dataset] task root: {prepared.task_root}")  # 打印任务根
        if prepared.raw_root is not None:  # 有原始目录
            print(f"[dataset] lerobot: {prepared.raw_root}")  # 打印 LeRobot 目录
        print(f"[dataset] hdf5: {prepared.hdf5_path}")  # 打印 HDF5 路径
        print(f"[dataset] action config: {prepared.action_config_path}")  # 打印动作配置
        print(f"[dataset] action normalization: {prepared.action_normalization}")  # 打印动作归一化
        if prepared.obs_yaml_path is not None:  # 有观测 YAML
            print(f"[dataset] obs yaml: {prepared.obs_yaml_path}")  # 打印观测 YAML
        if generated_config_path is not None:  # 有生成配置
            print(f"[config] effective config: {generated_config_path}")  # 打印配置路径
        print(f"[models] output dir: {config.train.output_dir}")  # 打印模型输出目录

    if args.prepare_only:  # 仅准备模式
        return  # 结束

    device = TorchUtils.get_torch_device(try_to_use_cuda=config.train.cuda)  # 选择训练设备
    result = "finished run successfully!"  # 默认成功信息
    try:  # 尝试训练
        _robomimic_train(config, device=device, resume=args.resume)  # 执行训练
    except Exception as exc:  # 捕获异常
        result = f"run failed with error:\n{exc}\n\n{traceback.format_exc()}"  # 组织错误信息
        print(result)  # 打印
        sys.exit(1)  # 以非零退出
    print(result)  # 打印结果


if __name__ == "__main__":  # 作为脚本运行
    main(parse_args())  # 解析参数并执行主入口
