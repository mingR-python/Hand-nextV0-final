"""Convert LeRobot datasets to robomimic HDF5 datasets.

Converted files store flat robomimic actions, split action component datasets,
rewards, dones, empty states, observations, and the dataset metadata robomimic
uses to reconstruct DexSuite environments. Action components are derived from
`meta/action_layout.json` and controller details from `meta/env_config.json`.
"""

from __future__ import annotations  # 启用延迟求值的注解

import json  # JSON 读写
from contextlib import suppress  # 静默忽略异常的上下文工具
from dataclasses import dataclass  # 数据类装饰器
from pathlib import Path  # 文件路径操作
from typing import Any  # 任意类型

import h5py  # HDF5 文件读写
import numpy as np  # 数值计算库
import torch  # PyTorch 张量
from huggingface_hub import HfFileSystem  # HuggingFace 文件系统（读取远端数据集元数据）
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # LeRobot 数据集类

_NON_TC_BACKENDS = ("pyav", "video_reader", "decord")  # 非 torchcodec 的视频解码后端候选


# ------------------------- IO helpers -------------------------  # 以下为输入输出辅助函数


def is_hf_repo_id(s: str) -> bool:  # 判断字符串是否为 HuggingFace 仓库 ID
    try:  # 尝试按本地路径判断
        return ("/" in s) and (not Path(s).expanduser().is_dir())  # 含斜杠且本地不是目录则视为 HF 仓库
    except Exception:  # 判断过程出错
        return True  # 保守地视为 HF 仓库


def load_env_config(repo_or_root: str) -> dict[str, Any]:  # 读取环境配置 JSON
    if is_hf_repo_id(repo_or_root):  # 远端数据集
        fs = HfFileSystem()  # 创建 HF 文件系统
        with fs.open(f"datasets/{repo_or_root}/meta/env_config.json", "r") as f:  # 打开远端环境配置
            return json.load(f)  # 解析并返回
    else:  # 本地数据集
        with (Path(repo_or_root) / "meta" / "env_config.json").open() as f:  # 打开本地环境配置
            return json.load(f)  # 解析并返回


def load_action_layout(repo_or_root: str) -> dict[str, Any]:  # 读取动作布局 JSON
    if is_hf_repo_id(repo_or_root):  # 远端数据集
        fs = HfFileSystem()  # 创建 HF 文件系统
        with fs.open(f"datasets/{repo_or_root}/meta/action_layout.json", "r") as f:  # 打开远端动作布局
            return json.load(f)  # 解析并返回
    else:  # 本地数据集
        p = Path(repo_or_root) / "meta" / "action_layout.json"  # 本地动作布局路径
        if not p.exists():  # 文件不存在
            raise FileNotFoundError(f"Missing {p}")  # 抛出错误
        with p.open() as f:  # 打开文件
            return json.load(f)  # 解析并返回


def to_np1(x, dtype) -> np.ndarray:  # 将输入转为指定类型的一维 numpy 数组
    if isinstance(x, torch.Tensor):  # 若为张量
        x = x.detach().cpu().numpy()  # 分离梯度并转到 CPU numpy
    arr = np.asarray(x)  # 转为 numpy 数组
    if arr.shape == ():  # 标量
        arr = arr.reshape(1)  # 至少一维
    return arr.astype(dtype, copy=False)  # 转换类型（尽量不复制）


def obs_storage_array(value: Any) -> np.ndarray:  # 将观测值转为适合存储的数组
    arr = np.asarray(value)  # 转为 numpy 数组
    if np.issubdtype(arr.dtype, np.floating):  # 浮点类型
        return arr.astype(np.float32, copy=False)  # 统一转 float32
    return arr  # 其他类型原样返回


# ------------------------- obs/image helpers -------------------------  # 以下为观测/图像辅助函数


def is_image_like(v: Any) -> bool:  # 判断值是否像图像
    try:  # 尝试转为数组
        a = np.asarray(v)  # 转为 numpy 数组
    except Exception:  # 转换失败
        return False  # 非图像
    if a.ndim == 3:  # 三维数组
        if a.shape[-1] in (1, 3, 4):  # 末维像通道（HWC）
            return True  # 是图像
        if a.shape[0] in (1, 3, 4):  # 首维像通道（CHW）
            return True  # 是图像
    return a.ndim == 4 and (a.shape[-1] in (1, 3, 4) or a.shape[1] in (1, 3, 4))  # 四维且通道维合法


def is_numeric_array(v: Any) -> bool:  # 判断值是否为数值数组
    try:  # 尝试转为数组
        a = np.asarray(v)  # 转为 numpy 数组
    except Exception:  # 转换失败
        return False  # 非数值
    if a.dtype == np.uint8:  # 无符号 8 位整型
        return True  # 视为数值
    return np.issubdtype(a.dtype, np.number) or (a.dtype == np.bool_)  # 数值或布尔


def ensure_uint8_hwc(arr: np.ndarray) -> np.ndarray:  # 将图像规范为 (T,H,W,C) 的 uint8
    a = np.asarray(arr)  # 转为数组
    # CHW -> add time dim  # CHW 转 HWC 并补时间维
    if a.ndim == 3 and a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):  # 无时间维的 CHW
        a = np.transpose(a, (1, 2, 0))  # CHW -> HWC  # 转置为 HWC
        a = a[None, ...]  # (1,H,W,C)  # 补时间维
    if a.ndim == 4:  # 四维数组
        if a.shape[1] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):  # 通道在第二维
            a = np.transpose(a, (0, 2, 3, 1))  # 转为 (T,H,W,C)
        if a.dtype != np.uint8:  # 非 uint8
            if np.issubdtype(a.dtype, np.floating):  # 浮点图像
                mx = float(a.max()) if a.size else 1.0  # 取最大值判断量纲
                if mx <= 1.01:  # 若已归一化到 [0,1]
                    a = (a * 255.0).round()  # 放大到 0..255
                a = np.clip(a, 0, 255).astype(np.uint8)  # 截断并转 uint8
            else:  # 非浮点
                a = a.astype(np.uint8)  # 直接转 uint8
        if a.ndim != 4 or a.shape[-1] not in (1, 3, 4):  # 校验最终形状
            raise ValueError(f"expected (T,H,W,C) uint8-ish, got {a.shape} {a.dtype}")  # 形状非法报错
    return a  # 返回规范图像


def obs_key_clean(k: str) -> str:  # 清理观测键名
    if k.startswith("obs."):  # 去掉 obs. 前缀
        k = k.split("obs.", 1)[1]  # 取前缀之后的部分
    return k.replace(".", "_")  # 点号替换为下划线


def repo_id_from_local_root(root: Path) -> str:  # 从本地快照目录名还原仓库 ID
    """Recover a LeRobot repo id from a local snapshot folder name."""
    if "__" in root.name:  # 目录名含双下划线
        owner, repo = root.name.split("__", 1)  # 拆分为 owner 与 repo
        return f"{owner}/{repo}"  # 拼接为仓库 ID
    return root.name  # 否则直接用目录名


def _local_lerobot_root(repo_or_root: str) -> Path | None:  # 返回本地 LeRobot 根目录
    if is_hf_repo_id(repo_or_root):  # 远端数据集
        return None  # 无本地根目录
    root = Path(repo_or_root).expanduser().resolve()  # 解析本地路径
    if not (root / "data").is_dir() or not (root / "meta").is_dir():  # 缺少 data 或 meta 目录
        return None  # 不是有效的本地数据集
    return root  # 返回根目录


def _local_parquet_files(root: Path) -> list[Path]:  # 列出本地所有 parquet 数据文件
    return sorted((root / "data").glob("**/*.parquet"))  # 递归匹配并排序


def _load_local_features(root: Path) -> dict[str, Any]:  # 读取本地数据集的特征描述
    info_path = root / "meta" / "info.json"  # info.json 路径
    if not info_path.is_file():  # 文件不存在
        return {}  # 返回空字典
    with info_path.open(encoding="utf-8") as file:  # 以 UTF-8 打开
        info = json.load(file)  # 解析 JSON
    features = info.get("features", {})  # 取 features 段
    return features if isinstance(features, dict) else {}  # 是字典才返回，否则空字典


def _is_visual_column(key: str, features: dict[str, Any]) -> bool:  # 判断列是否为视觉列
    lower_key = key.lower()  # 键名转小写
    feature = features.get(key, {})  # 取该列特征描述
    dtype = feature.get("dtype") if isinstance(feature, dict) else None  # 取 dtype
    return dtype == "video" or lower_key.startswith("obs.cameras.")  # 视频或相机前缀即为视觉列


def _local_parquet_columns(root: Path, *, no_images: bool) -> list[str]:  # 选择要读取的 parquet 列
    import pyarrow.parquet as pq  # 延迟导入 pyarrow 的 parquet 模块

    parquet_files = _local_parquet_files(root)  # 列出 parquet 文件
    if not parquet_files:  # 没有文件
        raise FileNotFoundError(f"No parquet files found under {root / 'data'}")  # 抛出错误

    schema_names = pq.ParquetFile(parquet_files[0]).schema_arrow.names  # 读取第一个文件的列名
    features = _load_local_features(root)  # 读取特征描述
    columns: list[str] = []  # 结果列列表
    for key in schema_names:  # 遍历所有列
        if key not in {  # 若列不属于保留的基础列
            "action",  # 动作
            "reward",  # 奖励
            "success",  # 成功
            "truncated",  # 截断
            "failure",  # 失败
            "episode_index",  # 回合索引
        } and not key.startswith("obs."):  # 且不是观测列
            continue  # 跳过
        if no_images and _is_visual_column(key, features):  # 要求无图像且该列为视觉列
            continue  # 跳过视觉列
        columns.append(key)  # 保留该列

    if "episode_index" not in columns:  # 缺少回合索引列
        raise KeyError("Local parquet dataset is missing required 'episode_index'.")  # 抛出错误
    if "action" not in columns:  # 缺少动作列
        raise KeyError("Local parquet dataset is missing required 'action'.")  # 抛出错误
    return columns  # 返回列列表


def _iter_local_parquet_rows(  # 逐行迭代本地 parquet 数据
    root: Path,  # 本地根目录
    *,  # 仅关键字参数
    columns: list[str],  # 要读取的列
    batch_size: int,  # 批大小
):
    import pyarrow.parquet as pq  # 延迟导入 parquet 模块

    row_index = 0  # 全局行号
    for parquet_file in _local_parquet_files(root):  # 遍历每个 parquet 文件
        parquet = pq.ParquetFile(parquet_file)  # 打开 parquet 文件
        present = [key for key in columns if key in parquet.schema_arrow.names]  # 取文件中实际存在的列
        for batch in parquet.iter_batches(  # 按批迭代
            batch_size=max(1, int(batch_size)),  # 批大小至少为 1
            columns=present,  # 指定列
        ):
            for row in batch.to_pylist():  # 将批转为行字典
                yield row_index, row  # 产出全局行号与行数据
                row_index += 1  # 行号递增


# ------------------------- action components (flat names) -------------------------  # 动作分量（扁平命名）


@dataclass
class Component:  # 描述一个动作分量
    key: str  # "action/<flat_component_name>" e.g. "action/eef_pos", "action/left_gripper"  # 分量键，如动作/末端位置
    start: int  # 在扁平动作向量中的起始索引
    stop: int  # 结束索引（不含）
    width: int  # 分量维度
    controller: str  # 控制器名称
    side: str | None  # "left" | "right" | None  # 手臂侧别，可为空
    kind: str  # "pos"|"rot"|"quat"|"gripper"|"generic"  # 分量类型
    normalized_in_env: bool  # 是否在环境中已归一化
    recommended_norm: str | None  # "none"|"min_max"|"gaussian"|None  # 推荐归一化方式
    rot_format: str | None  # "axis_angle"|"quat_wxyz"|None  # 旋转表示格式


def _robot_node(env: dict[str, Any], side: str | None) -> dict[str, Any]:  # 取环境配置中的机器人节点
    robot = env.get("options", {}).get("robot", {})  # 取 options.robot
    if side in ("left", "right"):  # 双臂的左或右
        return robot.get(side, {}) or {}  # 返回对应侧节点
    return robot.get("single", {}) or {}  # 否则返回单臂节点


def _ctrl_info(env: dict[str, Any], role: str, side: str | None) -> tuple[str, bool]:  # 读取控制器名称与归一化标志
    node = _robot_node(env, side)  # 取机器人节点
    key = "manipulator_controller" if role == "manipulator" else "gripper_controller"  # 按角色选择控制器键
    ctrl = node.get(key, {}) or {}  # 取控制器配置
    name = str(  # 控制器名称（多字段回退）
        ctrl.get("name")  # 优先 name
        or ctrl.get("type")  # 其次 type
        or ctrl.get("controller")  # 再次 controller
        or "UnknownController",  # 最后默认
    )
    normalized = bool(ctrl.get("config", {}).get("normalized", False))  # 是否归一化
    return name, normalized  # 返回名称与标志


def _side_role(seg_name: str) -> tuple[str | None, str]:  # 从段名解析侧别与角色
    toks = str(seg_name).split(".")  # 按点拆分
    if len(toks) >= 2 and toks[0] in ("left", "right"):  # 首段为 left/right
        return toks[0], toks[-1]  # 返回侧别与末段角色
    return None, toks[-1]  # 无侧别，末段为角色


def _rec_norm(ctrl_lower: str, kind: str, normalized_flag: bool) -> str | None:  # 推荐归一化方式
    if normalized_flag:  # 已在环境中归一化
        return "none"  # 无需再归一化
    if "osc" in ctrl_lower or "ik" in ctrl_lower:  # OSC/IK 控制器
        if kind == "pos":  # 位置
            return "min_max"  # 用最小最大归一化
        if kind == "rot":  # 旋转
            return "gaussian"  # 用高斯归一化
        if kind == "quat":  # 四元数
            return "none"  # do not normalize quaternions  # 四元数不归一化
    if "joint_position" in ctrl_lower or "grip" in ctrl_lower:  # 关节/夹爪控制
        return "min_max"  # 最小最大归一化
    if kind == "generic":  # 通用分量
        return "gaussian"  # 高斯归一化
    return None  # 其他情况不推荐


def _flat_name(side: str | None, leaf: str) -> str:  # 生成扁平分量名
    return f"{side}_{leaf}" if side in ("left", "right") else leaf  # 有侧别则加前缀


def _path_for(side: str | None, leaf: str) -> str:  # 生成分量数据集路径
    return f"action/{_flat_name(side, leaf)}"  # 统一挂在 action/ 下


def build_components(layout: dict[str, Any], env: dict[str, Any]) -> list[Component]:  # 根据布局与配置构建动作分量
    segs = sorted(layout.get("segments", []), key=lambda s: int(s.get("start", 0)))  # 按起始索引排序各段
    comps: list[Component] = []  # 分量结果列表
    for seg in segs:  # 遍历每个动作段
        name_raw = str(seg.get("name", "segment"))  # 段名
        side, role = _side_role(name_raw)  # 解析侧别与角色
        start = int(seg.get("start", 0))  # 起始索引
        stop = int(seg.get("stop", start))  # 结束索引
        ctrl_typ = str(seg.get("ctrl_type", ""))  # 段内的控制器类型字符串

        if role in ("manipulator", "gripper"):  # 机械臂或夹爪角色
            ctrl_name, norm_flag = _ctrl_info(env, role, side)  # 从环境配置读取控制器信息
        else:  # 其他角色
            ctrl_name, norm_flag = (ctrl_typ or "UnknownController", False)  # 使用段内类型，不归一化

        ctrl_l = ctrl_name.lower()  # 控制器名转小写便于匹配

        if role == "manipulator":  # 机械臂段
            # absolute quaternion controller?  # 是否为绝对四元数控制器
            is_abs_quat = (  # 判断条件
                "osc" in ctrl_l  # OSC 控制器
                and "quat" in ctrl_l  # 四元数
                and ("abs" in ctrl_l or "absolute" in ctrl_l)  # 绝对
            )
            if is_abs_quat:  # 绝对四元数控制
                end_pos = min(start + 3, stop)  # 位置占 3 维
                end_quat = min(end_pos + 4, stop)  # 四元数占 4 维
                # pos  # 位置分量
                comps.append(  # 追加位置分量
                    Component(
                        key=_path_for(side, "eef_pos"),  # 分量键
                        start=start,  # 起始
                        stop=end_pos,  # 结束
                        width=end_pos - start,  # 维度
                        controller=ctrl_name,  # 控制器
                        side=side,  # 侧别
                        kind="pos",  # 类型位置
                        normalized_in_env=norm_flag,  # 归一化标志
                        recommended_norm=_rec_norm(ctrl_l, "pos", norm_flag),  # 推荐归一化
                        rot_format=None,  # 位置无旋转格式
                    ),
                )
                # quat  # 四元数分量
                if end_quat > end_pos:  # 存在四元数部分
                    comps.append(  # 追加四元数分量
                        Component(
                            key=_path_for(side, "eef_quat"),  # 分量键
                            start=end_pos,  # 起始
                            stop=end_quat,  # 结束
                            width=end_quat - end_pos,  # 维度
                            controller=ctrl_name,  # 控制器
                            side=side,  # 侧别
                            kind="quat",  # 类型四元数
                            normalized_in_env=norm_flag,  # 归一化标志
                            recommended_norm=_rec_norm(ctrl_l, "quat", norm_flag),  # 推荐归一化
                            rot_format="quat_wxyz",  # 旋转格式
                        ),
                    )
                # extras if any  # 其余多余维度
                if stop > end_quat:  # 存在额外维度
                    comps.append(  # 追加通用分量
                        Component(
                            key=_path_for(side, "extra"),  # 分量键
                            start=end_quat,  # 起始
                            stop=stop,  # 结束
                            width=stop - end_quat,  # 维度
                            controller=ctrl_name,  # 控制器
                            side=side,  # 侧别
                            kind="generic",  # 类型通用
                            normalized_in_env=norm_flag,  # 归一化标志
                            recommended_norm=_rec_norm(ctrl_l, "generic", norm_flag),  # 推荐归一化
                            rot_format=None,  # 无旋转格式
                        ),
                    )
            else:  # 非绝对四元数控制（位置 + 轴角旋转）
                end_pos = min(start + 3, stop)  # 位置占 3 维
                end_rot = min(end_pos + 3, stop)  # 轴角旋转占 3 维
                comps.append(  # 追加位置分量
                    Component(
                        key=_path_for(side, "eef_pos"),  # 分量键
                        start=start,  # 起始
                        stop=end_pos,  # 结束
                        width=end_pos - start,  # 维度
                        controller=ctrl_name,  # 控制器
                        side=side,  # 侧别
                        kind="pos",  # 类型位置
                        normalized_in_env=norm_flag,  # 归一化标志
                        recommended_norm=_rec_norm(ctrl_l, "pos", norm_flag),  # 推荐归一化
                        rot_format=None,  # 无旋转格式
                    ),
                )
                if end_rot > end_pos:  # 存在旋转部分
                    comps.append(  # 追加旋转分量
                        Component(
                            key=_path_for(side, "eef_rot"),  # 分量键
                            start=end_pos,  # 起始
                            stop=end_rot,  # 结束
                            width=end_rot - end_pos,  # 维度
                            controller=ctrl_name,  # 控制器
                            side=side,  # 侧别
                            kind="rot",  # 类型旋转
                            normalized_in_env=norm_flag,  # 归一化标志
                            recommended_norm=_rec_norm(ctrl_l, "rot", norm_flag),  # 推荐归一化
                            rot_format="axis_angle",  # 旋转格式轴角
                        ),
                    )
                if stop > end_rot:  # 存在额外维度
                    comps.append(  # 追加通用分量
                        Component(
                            key=_path_for(side, "extra"),  # 分量键
                            start=end_rot,  # 起始
                            stop=stop,  # 结束
                            width=stop - end_rot,  # 维度
                            controller=ctrl_name,  # 控制器
                            side=side,  # 侧别
                            kind="generic",  # 类型通用
                            normalized_in_env=norm_flag,  # 归一化标志
                            recommended_norm=_rec_norm(ctrl_l, "generic", norm_flag),  # 推荐归一化
                            rot_format=None,  # 无旋转格式
                        ),
                    )
        elif role == "gripper":  # 夹爪段
            comps.append(  # 追加夹爪分量
                Component(
                    key=_path_for(side, "gripper"),  # 分量键
                    start=start,  # 起始
                    stop=stop,  # 结束
                    width=stop - start,  # 维度
                    controller=ctrl_name,  # 控制器
                    side=side,  # 侧别
                    kind="gripper",  # 类型夹爪
                    normalized_in_env=norm_flag,  # 归一化标志
                    recommended_norm=_rec_norm(ctrl_l, "gripper", norm_flag),  # 推荐归一化
                    rot_format=None,  # 无旋转格式
                ),
            )
        else:  # 其他角色（通用段）
            # generic segment  # 通用动作段
            leaf = name_raw.replace(".", "_")  # 段名中的点替换为下划线
            comps.append(  # 追加通用分量
                Component(
                    key=_path_for(None, leaf),  # 分量键（无侧别）
                    start=start,  # 起始
                    stop=stop,  # 结束
                    width=stop - start,  # 维度
                    controller=ctrl_name or ctrl_typ,  # 控制器（回退到类型）
                    side=None,  # 无侧别
                    kind="generic",  # 类型通用
                    normalized_in_env=norm_flag,  # 归一化标志
                    recommended_norm=_rec_norm(ctrl_l, "generic", norm_flag),  # 推荐归一化
                    rot_format=None,  # 无旋转格式
                ),
            )
    return comps  # 返回分量列表


# ------------------------- running stats -------------------------  # 以下为运行时统计


@dataclass
class RunningStats:  # 在线统计（均值/方差/最值）
    width: int  # 维度
    count: int = 0  # 样本数
    mean: np.ndarray | None = None  # 均值
    M2: np.ndarray | None = None  # 平方差累计
    minv: np.ndarray | None = None  # 最小值
    maxv: np.ndarray | None = None  # 最大值

    def update(self, x: np.ndarray):  # 更新统计量
        x = np.asarray(x, dtype=np.float64).reshape(self.width)  # 转为 float64 并整形到固定维度
        if self.mean is None:  # 首次更新
            self.mean = np.zeros(self.width, dtype=np.float64)  # 初始化均值
            self.M2 = np.zeros(self.width, dtype=np.float64)  # 初始化平方差
            self.minv = np.full(self.width, np.inf, dtype=np.float64)  # 最小值初始为正无穷
            self.maxv = np.full(self.width, -np.inf, dtype=np.float64)  # 最大值初始为负无穷
        self.count += 1  # 样本数加一
        delta = x - self.mean  # 与旧均值的差
        self.mean += delta / self.count  # 增量更新均值
        delta2 = x - self.mean  # 与新均值的差
        self.M2 += delta * delta2  # 累加平方差
        self.minv = np.minimum(self.minv, x)  # 更新最小值
        self.maxv = np.maximum(self.maxv, x)  # 更新最大值

    def to_dict(self) -> dict:  # 转为字典
        if self.count == 0:  # 无样本
            z = [0.0] * self.width  # 全零列表
            return {"count": 0, "min": z, "max": z, "mean": z, "std": z}  # 返回零统计
        var = self.M2 / max(1, self.count)  # 计算方差
        std = np.sqrt(np.maximum(var, 1e-12))  # 计算标准差（加小量防负）
        return {  # 返回统计字典
            "count": int(self.count),  # 样本数
            "min": self.minv.tolist(),  # 最小值列表
            "max": self.maxv.tolist(),  # 最大值列表
            "mean": self.mean.tolist(),  # 均值列表
            "std": std.tolist(),  # 标准差列表
        }


# ------------------------- HDF5 writer -------------------------  # 以下为 HDF5 写入器


class EpisodeWriter:  # 单个 demo 的写入器
    """Per-demo writer:
    - data/demo_k/actions
    - data/demo_k/action/<flat_component>
    - rewards, dones, states
    - obs/<key> and next_obs/<key> (images optional)
    """

    def __init__(  # 初始化 demo 写入器
        self,  # 实例
        parent_group: h5py.Group,  # 父组（data 组）
        demo_name: str,  # demo 名称
        *,  # 仅关键字参数
        total_dim: int,  # 动作总维度
        components: list[Component],  # 动作分量
        comp_stats: dict[str, RunningStats],  # 各分量统计
        chunk_frames: int = 128,  # 分块帧数
        compression: str | None = None,  # 压缩算法
        compression_opts: int | None = None,  # 压缩选项
        no_images: bool = False,  # 是否不存图像
    ):
        self.grp = parent_group.create_group(demo_name)  # 创建 demo 组
        self.pos = 0  # 当前已写入帧位置
        self.total_dim = int(total_dim)  # 动作总维度
        self.components = components  # 动作分量列表
        self.comp_stats = comp_stats  # 分量统计映射

        self.chunk = int(max(1, chunk_frames))  # 分块大小至少为 1
        self.compression = compression  # 压缩算法
        self.compression_opts = compression_opts  # 压缩选项
        self.no_images = bool(no_images)  # 是否跳过图像

        # datasets  # 数据集句柄
        self.actions_ds: h5py.Dataset | None = None  # 扁平动作数据集
        self.rewards_ds: h5py.Dataset | None = None  # 奖励数据集
        self.dones_ds: h5py.Dataset | None = None  # 结束标志数据集

        self.action_dsets: dict[str, h5py.Dataset] = {}  # 各分量数据集
        self.buf_action_comp: dict[str, list[np.ndarray]] = {  # 各分量缓冲
            c.key: [] for c in components  # 每个分量一个空列表
        }

        self.obs_dsets: dict[str, h5py.Dataset] = {}  # 观测数据集
        self.next_obs_dsets: dict[str, h5py.Dataset] = {}  # 下一观测数据集
        self.last_frame: dict[str, np.ndarray] = {}  # 各观测键的最后一帧
        self.buf_obs: dict[str, list[np.ndarray]] = {}  # 观测缓冲

        self.buf_actions_concat: list[np.ndarray] = []  # 扁平动作缓冲
        self.buf_rewards: list[float] = []  # 奖励缓冲
        self.buf_dones: list[bool] = []  # 结束标志缓冲

    def _ensure_actions_ds(self) -> h5py.Dataset:  # 确保扁平动作数据集存在
        if self.actions_ds is not None:  # 已创建
            return self.actions_ds  # 直接返回
        dim = self.total_dim  # 动作维度
        self.actions_ds = self.grp.create_dataset(  # 创建可扩展数据集
            "actions",  # 名称
            shape=(0, dim),  # 初始空
            maxshape=(None, dim),  # 可沿帧维扩展
            chunks=(min(self.chunk, max(1, self.chunk)), dim),  # 分块形状
            dtype=np.float32,  # 数据类型
            compression=self.compression,  # 压缩算法
            compression_opts=self.compression_opts if self.compression else None,  # 压缩选项
        )
        return self.actions_ds  # 返回数据集

    def _ensure_action_comp_ds(self, full_key: str, width: int) -> h5py.Dataset:  # 确保分量数据集存在
        # full_key is 'action/<flat_name>'. Create group 'action' and dataset <flat_name>.  # 分割路径创建分组与数据集
        parts = full_key.split("/")  # 按斜杠拆分
        g = self.grp  # 从 demo 组开始
        for p in parts[:-1]:  # 逐级创建分组
            g = g.require_group(p)  # 获取或创建分组
        name = parts[-1]  # 数据集名
        if name in g:  # 若已存在
            return g[name]  # type: ignore  # 直接返回已有数据集
        return g.create_dataset(  # 创建可扩展数据集
            name,  # 名称
            shape=(0, width),  # 初始空
            maxshape=(None, width),  # 可扩展
            chunks=(min(self.chunk, max(1, self.chunk)), width),  # 分块形状
            dtype=np.float32,  # 数据类型
            compression=self.compression,  # 压缩
            compression_opts=self.compression_opts if self.compression else None,  # 压缩选项
        )

    def _ensure_obs_ds(self, key: str, proto: np.ndarray):  # 确保观测与下一观测数据集存在
        if key in self.obs_dsets:  # 已创建
            return  # 直接返回
        arr = obs_storage_array(proto)  # 规范化观测数组
        if is_image_like(arr):  # 若为图像
            arr = ensure_uint8_hwc(arr)  # 规范为 uint8 HWC
            if arr.ndim == 4:  # 带时间维
                arr = arr[0]  # 取首帧作为原型
        elif arr.ndim == 0:  # 标量
            arr = arr.reshape(1)  # 至少一维
        ch = (min(self.chunk, 64), *arr.shape)  # 观测分块形状
        self.obs_dsets[key] = self.grp.create_dataset(  # 创建观测数据集
            f"obs/{key}",  # 路径
            shape=(0, *arr.shape),  # 初始空
            maxshape=(None, *arr.shape),  # 可扩展
            chunks=ch,  # 分块形状
            dtype=arr.dtype,  # 数据类型
            compression=self.compression,  # 压缩
            compression_opts=self.compression_opts if self.compression else None,  # 压缩选项
        )
        self.next_obs_dsets[key] = self.grp.create_dataset(  # 创建下一观测数据集
            f"next_obs/{key}",  # 路径
            shape=(0, *arr.shape),  # 初始空
            maxshape=(None, *arr.shape),  # 可扩展
            chunks=ch,  # 分块形状
            dtype=arr.dtype,  # 数据类型
            compression=self.compression,  # 压缩
            compression_opts=self.compression_opts if self.compression else None,  # 压缩选项
        )
        self.buf_obs.setdefault(key, [])  # 初始化观测缓冲

    def append(self, item: dict[str, Any]):  # 追加一帧样本
        # actions  # 动作
        if "action" in item:  # 样本含动作
            a = to_np1(item["action"], np.float32).reshape(-1)  # 转为 float32 一维
            if a.size != self.total_dim:  # 维度不符
                if a.size < self.total_dim:  # 维度不足
                    pad = np.zeros((self.total_dim - a.size,), dtype=np.float32)  # 用零补齐
                    a = np.concatenate([a, pad], axis=0)  # 拼接
                else:  # 维度过多
                    a = a[: self.total_dim]  # 截断
            self.buf_actions_concat.append(a)  # 加入扁平动作缓冲
            for c in self.components:  # 遍历分量
                seg = a[c.start : c.stop].astype(np.float32, copy=False)  # 切出该分量
                self.buf_action_comp[c.key].append(seg)  # 加入分量缓冲
                self.comp_stats[c.key].update(seg)  # 更新分量统计

        # rewards  # 奖励
        if "reward" in item:  # 样本含奖励
            r = to_np1(item["reward"], np.float32)  # 转为 float32
            if self.rewards_ds is None:  # 尚未创建奖励数据集
                self.rewards_ds = self.grp.create_dataset(  # 创建奖励数据集
                    "rewards",  # 名称
                    shape=(0,),  # 初始空
                    maxshape=(None,),  # 可扩展
                    chunks=(min(self.chunk, 1024),),  # 分块形状
                    dtype=np.float32,  # 数据类型
                    compression=self.compression,  # 压缩
                    compression_opts=self.compression_opts  # 压缩选项
                    if self.compression  # 有压缩算法时
                    else None,  # 否则 None
                )
            self.buf_rewards.append(float(r.reshape(-1)[0]) if r.size else 0.0)  # 加入奖励缓冲（空值用 0）

        # dones  # 结束标志
        s = (  # 成功标志
            bool(to_np1(item.get("success", False), np.bool_).reshape(-1)[0])  # 读取 success
            if "success" in item  # 样本含 success
            else False  # 否则 False
        )
        t = (  # 截断标志
            bool(to_np1(item.get("truncated", False), np.bool_).reshape(-1)[0])  # 读取 truncated
            if "truncated" in item  # 样本含 truncated
            else False  # 否则 False
        )
        self.buf_dones.append(s or t)  # 成功或截断即结束

        # obs  # 观测
        for k, v in item.items():  # 遍历样本字段
            if not str(k).startswith("obs."):  # 只处理观测字段
                continue  # 跳过其他字段
            if not is_numeric_array(v):  # 只处理数值数组
                continue  # 跳过非数值
            ok = obs_key_clean(k)  # 清理键名
            img_like = is_image_like(v)  # 是否图像
            if self.no_images and img_like:  # 要求无图像且是图像
                continue  # 跳过图像
            self._ensure_obs_ds(ok, v)  # 确保数据集存在
            arr = obs_storage_array(v)  # 规范化数组
            if img_like:  # 图像
                arr = ensure_uint8_hwc(arr)  # 规范为 uint8 HWC
                if arr.ndim == 4:  # 带时间维
                    arr = arr[0]  # 取首帧
            elif arr.ndim == 0:  # 标量
                arr = arr.reshape(1)  # 至少一维
            self.buf_obs.setdefault(ok, []).append(arr)  # 加入观测缓冲

        # flush on block  # 达到分块大小则落盘
        if len(self.buf_dones) >= self.chunk:  # 缓冲帧数达到分块
            self.flush()  # 刷新写入

    def flush(self):  # 将缓冲写入数据集
        batch_size = len(self.buf_dones)  # 缓冲帧数
        if batch_size == 0:  # 无缓冲
            return  # 直接返回
        start, end = self.pos, self.pos + batch_size  # 本次写入区间

        # dones  # 写入结束标志
        if self.dones_ds is None:  # 尚未创建
            self.dones_ds = self.grp.create_dataset(  # 创建结束标志数据集
                "dones",  # 名称
                shape=(0,),  # 初始空
                maxshape=(None,),  # 可扩展
                chunks=(min(self.chunk, 1024),),  # 分块形状
                dtype=np.bool_,  # 布尔类型
                compression=self.compression,  # 压缩
                compression_opts=self.compression_opts if self.compression else None,  # 压缩选项
            )
        self.dones_ds.resize(end, axis=0)  # 扩展到新长度
        self.dones_ds[start:end] = np.asarray(self.buf_dones, dtype=np.bool_)  # 写入缓冲

        # rewards  # 写入奖励
        if self.rewards_ds is not None and self.buf_rewards:  # 数据集存在且有缓冲
            self.rewards_ds.resize(end, axis=0)  # 扩展
            self.rewards_ds[start:end] = np.asarray(self.buf_rewards, dtype=np.float32)  # 写入

        # flat actions  # 写入扁平动作
        if self.buf_actions_concat:  # 有动作缓冲
            ds = self._ensure_actions_ds()  # 确保数据集
            arr = np.stack(self.buf_actions_concat, axis=0)  # (B, D)  # 堆叠为批
            ds.resize(end, axis=0)  # 扩展
            ds[start:end] = arr  # 写入

        # components  # 写入各分量
        for c in self.components:  # 遍历分量
            frames = self.buf_action_comp[c.key]  # 该分量缓冲
            if not frames:  # 无缓冲
                continue  # 跳过
            arr = np.stack(frames, axis=0)  # 堆叠
            ds = self.action_dsets.get(c.key)  # 取数据集
            if ds is None:  # 尚未创建
                ds = self._ensure_action_comp_ds(c.key, c.width)  # 创建
                self.action_dsets[c.key] = ds  # 记录
            ds.resize(end, axis=0)  # 扩展
            ds[start:end] = arr  # 写入

        # obs + next_obs  # 写入观测与下一观测
        for ok, frames in self.buf_obs.items():  # 遍历观测缓冲
            if not frames:  # 无缓冲
                continue  # 跳过
            arr = np.stack(frames, axis=0)  # 堆叠
            ds = self.obs_dsets[ok]  # 观测数据集
            ds.resize(end, axis=0)  # 扩展
            ds[start:end] = arr  # 写入

            dsn = self.next_obs_dsets[ok]  # 下一观测数据集
            if batch_size > 1:  # 多帧
                dsn.resize(end - 1, axis=0)  # 下一观测少一帧
                dsn[start : end - 1] = arr[1:]  # 用后续帧填充
            if self.pos > 0 and ok in self.last_frame:  # 非首块且有上一块最后一帧
                dsn.resize(end, axis=0)  # 扩展到新长度
                dsn[start - 1] = arr[0]  # 用本块首帧填补跨块衔接
            self.last_frame[ok] = arr[-1]  # 记录本块最后帧

        self.pos = end  # 更新写入位置
        self.buf_actions_concat.clear()  # 清空动作缓冲
        self.buf_rewards.clear()  # 清空奖励缓冲
        self.buf_dones.clear()  # 清空结束标志缓冲
        for k in list(self.buf_action_comp.keys()):  # 遍历分量缓冲
            self.buf_action_comp[k].clear()  # 清空
        for k in list(self.buf_obs.keys()):  # 遍历观测缓冲
            self.buf_obs[k].clear()  # 清空

    def finalize(self) -> int:  # 结束写入并返回帧数
        self.flush()  # 刷出剩余缓冲
        length = self.pos  # 总帧数
        for ok, last in self.last_frame.items():  # 补齐每个观测的最后一帧
            dsn = self.next_obs_dsets[ok]  # 下一观测数据集
            if dsn.shape[0] < length:  # 长度不足
                dsn.resize(length, axis=0)  # 扩展到总长度
            dsn[length - 1] = last  # 写入最后一帧
        self.grp.create_dataset("states", shape=(length, 0))  # 创建空状态数据集
        self.grp.attrs["num_samples"] = length  # 记录样本数
        return length  # 返回帧数


# ------------------------- dataset + fallback -------------------------  # 数据集构建与后端回退


def _build_dataset_with_fallback(  # 尝试不同视频后端构建数据集
    repo_or_root: str,  # 数据集路径或仓库 ID
    preferred: str | None,  # 首选后端
    allow_fallback: bool,  # 是否允许回退
    download_videos: bool,  # 是否下载视频
) -> tuple[LeRobotDataset, str | None]:  # 返回数据集与实际后端
    tried: list[str | None] = []  # 已尝试的后端
    order: list[str | None]  # 尝试顺序
    if preferred in (None, "auto"):  # 首选自动
        order = [None, *_NON_TC_BACKENDS]  # 自动在前，其余后端在后
    else:  # 指定了后端
        order = [preferred] + [be for be in _NON_TC_BACKENDS if be != preferred]  # 指定后端优先

    last_err = None  # 最后一个错误
    for be in order:  # 按顺序尝试
        try:  # 尝试构建
            kwargs = {"download_videos": download_videos}  # 通用参数
            if be is not None:  # 指定了后端
                kwargs["video_backend"] = be  # 加入后端参数
            if is_hf_repo_id(repo_or_root):  # 远端数据集
                ds = LeRobotDataset(repo_or_root, **kwargs)  # 直接从仓库 ID 构建
            else:  # 本地数据集
                root = Path(repo_or_root).resolve()  # 解析本地路径
                ds = LeRobotDataset(  # 用本地路径构建
                    repo_id=repo_id_from_local_root(root),  # 还原仓库 ID
                    root=str(root),  # 本地根目录
                    **kwargs,  # 其他参数
                )

            # lightly validate  # 轻量校验
            _ = ds.hf_dataset[0] if not download_videos else ds[0]  # 读取首个样本以验证可访问
            print(f"[backend] Using video backend: {'auto' if be is None else be}")  # 打印使用的后端
            return ds, be  # 返回数据集与后端
        except Exception as e:  # 构建失败
            tried.append("auto" if be is None else be)  # 记录尝试过的后端
            last_err = e  # 记录错误
            if not allow_fallback:  # 不允许回退
                break  # 停止尝试
    raise RuntimeError(f"All backends failed (tried={tried}). Last error: {last_err}")  # 全部失败报错


# ------------------------- file-level metadata + external JSON -------------------------  # 文件级元数据与外部 JSON


def _write_file_attrs(  # 写入 HDF5 文件级属性
    f: h5py.File,  # HDF5 文件
    *,  # 仅关键字参数
    repo_or_root: str,  # 数据集路径或仓库 ID
    sample_keys: list[str],  # 样本键列表
    env_config: dict[str, Any],  # 环境配置
    action_layout: dict[str, Any],  # 动作布局
    components: list[Component],  # 动作分量
    stats_map: dict[str, RunningStats],  # 分量统计
):
    f.attrs["repo_id"] = repo_or_root  # 记录仓库标识
    f.attrs["sample_keys"] = json.dumps(sample_keys)  # 记录样本键
    f.attrs["action_layout"] = json.dumps(action_layout)  # 记录动作布局

    action_keys = [c.key for c in components]  # 所有分量键
    action_slices = {c.key: [int(c.start), int(c.stop)] for c in components}  # 各分量切片
    action_config = {  # 各分量配置
        c.key: {  # 分量键
            "controller": c.controller,  # 控制器
            "normalized_in_env": bool(c.normalized_in_env),  # 环境归一化标志
            "recommended_normalization": c.recommended_norm,  # 推荐归一化
            "rot_format": c.rot_format,  # 旋转格式
        }
        for c in components  # 遍历分量
    }
    f.attrs["robomimic_action"] = json.dumps(  # 记录 robomimic 动作映射
        {
            "action_keys": action_keys,  # 分量键
            "action_slices": action_slices,  # 切片
            "action_config": action_config,  # 配置
        },
    )
    f.attrs["action_components_stats"] = json.dumps(  # 记录分量统计
        {c.key: stats_map[c.key].to_dict() for c in components},  # 每个分量的统计字典
    )

    g = f.require_group("data")  # 获取或创建 data 组
    g.attrs["env_args"] = json.dumps(  # 记录环境参数
        {
            "env_name": env_config.get("task"),  # 环境名取自任务
            "type": 4,  # 环境类型编号
            "env_kwargs": env_config,  # 环境配置
        },
    )


def _write_external_action_config_json(  # 写出外部 action_config.json
    out_dir: Path,  # 输出目录
    *,  # 仅关键字参数
    repo_or_root: str,  # 仓库标识
    env_config: dict[str, Any],  # 环境配置
    action_layout: dict[str, Any],  # 动作布局
    components: list[Component],  # 动作分量
):
    """Produce action_config.json next to the HDF5, grouping components by original segments."""
    task = env_config.get("task")  # 任务名
    comps_by_range: dict[tuple[int, int], list[Component]] = {}  # 按区间分组的分量
    for c in components:  # 遍历分量
        comps_by_range.setdefault((c.start, c.stop), []).append(c)  # 按 (start, stop) 分组

    segs = sorted(  # 排序动作段
        action_layout.get("segments", []),  # 段列表
        key=lambda s: int(s.get("start", 0)),  # 按起始索引
    )
    robomimic_action_config = {  # 各分量的归一化配置
        c.key: {
            "normalization": None  # 归一化方式（可能为空）
            if c.normalized_in_env  # 环境中已归一化
            else None  # 或
            if c.recommended_norm == "none"  # 推荐不归一化
            else c.recommended_norm,  # 否则用推荐方式
        }
        for c in components  # 遍历分量
    }

    seg_out: list[dict[str, Any]] = []  # 输出段列表
    for seg in segs:  # 遍历每个段
        name_raw = str(seg.get("name", "segment"))  # 段名
        start = int(seg.get("start", 0))  # 起始
        stop = int(seg.get("stop", start))  # 结束
        width = int(seg.get("width", stop - start))  # 宽度
        ctrl_type = str(seg.get("ctrl_type", ""))  # 段内控制器类型

        # pick controller + normalized flag from env_config (if role known)  # 从环境配置取控制器与归一化标志
        side, role = _side_role(name_raw)  # 解析侧别与角色
        if role in ("manipulator", "gripper"):  # 已知角色
            ctrl_name, norm_flag = _ctrl_info(env_config, role, side)  # 读取控制器信息
        else:  # 其他角色
            ctrl_name, norm_flag = (ctrl_type or "UnknownController", False)  # 使用段内类型

        # collect parts: all components that live fully inside this seg  # 收集完全落在该段内的分量
        parts = [  # 段内部件列表
            {
                "name": "eef_pos"  # 位置部件名
                if c.kind == "pos"  # 位置类型
                else "eef_rot"  # 旋转部件名
                if c.kind == "rot"  # 旋转类型
                else "eef_quat"  # 四元数部件名
                if c.kind == "quat"  # 四元数类型
                else "gripper"  # 夹爪部件名
                if c.kind == "gripper"  # 夹爪类型
                else "extra",  # 其他
                "robomimic_id": c.key,  # 分量键
                "slice": [int(c.start), int(c.stop)],  # 切片
                "dim": int(c.width),  # 维度
                "normalized_in_env": bool(c.normalized_in_env),  # 环境归一化标志
                "normalization": robomimic_action_config[c.key]["normalization"],  # 归一化方式
                "recommended_normalization": c.recommended_norm,  # 推荐归一化
                "rot_format": c.rot_format,  # 旋转格式
            }
            for c in components  # 遍历分量
            if c.start >= start and c.stop <= stop  # 完全位于该段内
        ]

        seg_out.append(  # 追加段信息
            {
                "name": name_raw,  # 段名
                "start": start,  # 起始
                "stop": stop,  # 结束
                "width": width,  # 宽度
                "ctrl_type": ctrl_type or ctrl_name,  # 控制器类型
                "controller": ctrl_name,  # 控制器名
                "normalized": bool(norm_flag),  # 是否归一化
                "parts": parts,  # 部件
            },
        )

    payload = {  # 最终 JSON 内容
        "repo_id": repo_or_root,  # 仓库标识
        "task": task,  # 任务
        "total_dim": int(action_layout.get("total_dim", 0)),  # 总维度
        "action_keys": [c.key for c in components],  # 分量键
        "action_slices": {c.key: [int(c.start), int(c.stop)] for c in components},  # 切片
        "robomimic_action_config": robomimic_action_config,  # 动作归一化配置
        "segments": seg_out,  # 段信息
        "notes": "This file mirrors meta/action_layout.json and adds executable robomimic action mapping.",  # 说明
    }

    with (out_dir / "action_config.json").open("w") as f:  # 打开输出文件
        json.dump(payload, f, indent=2)  # 缩进 2 写出 JSON


# ------------------------- main conversion -------------------------  # 主转换流程


def convert_lerobot_to_hdf5(  # 将 LeRobot 数据集转换为 robomimic HDF5
    repo_or_root: str,  # 数据集路径或仓库 ID
    output_path: str,  # 输出目录
    split: str = "train",  # 数据划分（暂未使用）
    *,  # 仅关键字参数
    h5_basename: str  # HDF5 文件名基名
    | None = "dataset",  # <-- set by caller to repo name, e.g. "lift_ur5_robotiq"  # 由调用方设为仓库名
    video_backend: str | None = "auto",  # 视频后端
    allow_fallback: bool = True,  # 是否允许后端回退
    read_workers: int = 8,  # 读取线程数
    block_size: int = 128,  # 分块大小
    compression: str | None = None,  # 压缩算法
    compression_opts: int | None = None,  # 压缩选项
    no_images: bool = False,  # 是否不写入图像
) -> None:
    _ = split  # 占位：保留 split 参数但当前未使用
    out_dir = Path(output_path)  # 输出目录
    out_dir.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在

    # choose output h5 name  # 选择输出 HDF5 文件名
    base = (h5_basename or "dataset").strip()  # 基名，空则用 dataset
    out_h5 = out_dir / f"{base}.hdf5"  # 最终 HDF5 路径

    env_config = load_env_config(repo_or_root)  # 读取环境配置
    action_layout = load_action_layout(repo_or_root)  # 读取动作布局
    total_dim = int(action_layout.get("total_dim", 0))  # 动作总维度
    if total_dim <= 0:  # 维度非法
        raise ValueError("action_layout.total_dim must be > 0")  # 抛出错误

    components = build_components(action_layout, env_config)  # 构建动作分量
    stats_map: dict[str, RunningStats] = {  # 每个分量一个统计器
        c.key: RunningStats(c.width) for c in components  # 按维度创建
    }

    local_root = _local_lerobot_root(repo_or_root)  # 本地数据集根目录
    if no_images and local_root is not None:  # 本地数据且不存图像：直接流式读 parquet
        columns = _local_parquet_columns(local_root, no_images=True)  # 选择列
        sample_keys = sorted(columns)  # 样本键
        it = _iter_local_parquet_rows(  # 创建行迭代器
            local_root,  # 本地根目录
            columns=columns,  # 列
            batch_size=block_size,  # 批大小
        )
        used_be = "local-parquet"  # 记录使用的后端
        print("[convert] Streaming local parquet rows without LeRobotDataset.")  # 打印提示
    else:  # 否则使用 LeRobotDataset
        ds, used_be = _build_dataset_with_fallback(  # 构建数据集（带回退）
            repo_or_root,  # 数据集
            preferred=None if (video_backend in (None, "auto")) else video_backend,  # 首选后端
            allow_fallback=allow_fallback,  # 是否回退
            download_videos=not no_images,  # 不存图像则无需下载视频
        )

        # preview keys  # 预览样本键
        try:  # 尝试读取首个样本
            sample0 = ds.hf_dataset[0] if no_images else ds[0]  # 按模式读取
            sample_keys = sorted(sample0.keys())  # 取键并排序
        except Exception:  # 读取失败
            sample_keys = []  # 置为空

        # iterate (with prefetch)  # 迭代（带预取）
        indices = list(range(len(ds.hf_dataset) if no_images else len(ds)))  # 所有样本索引
        prefetch = max(block_size, read_workers * 2)  # 预取数量
        if read_workers <= 1:  # 单线程

            def _iter():  # 同步迭代器
                for i in indices:  # 遍历索引
                    yield i, (ds.hf_dataset[i] if no_images else ds[i])  # 产出索引与样本

            it = _iter()  # 创建迭代器
        else:  # 多线程
            import concurrent.futures as fut  # 延迟导入并发库

            def _iter():  # 并发迭代器
                with fut.ThreadPoolExecutor(max_workers=read_workers) as ex:  # 创建线程池
                    it_idx = iter(indices)  # 索引迭代器
                    inflight: dict[int, fut.Future] = {}  # 在途任务
                    getter = ds.hf_dataset.__getitem__ if no_images else ds.__getitem__  # 取样本函数
                    for _ in range(min(prefetch, len(indices))):  # 预热预取
                        i = next(it_idx, None)  # 取下一个索引
                        if i is None:  # 已取完
                            break  # 停止预热
                        inflight[i] = ex.submit(getter, i)  # 提交任务
                    next_i = indices[0] if indices else None  # 下一个要产出的索引
                    while inflight:  # 有在途任务
                        futr = inflight.pop(next_i)  # 取最早索引的任务
                        yield next_i, futr.result()  # 产出已完成的样本
                        j = next(it_idx, None)  # 取后续索引
                        if j is not None:  # 还有样本
                            inflight[j] = ex.submit(getter, j)  # 提交新任务
                        next_i += 1  # 推进索引
                        while next_i not in inflight and inflight:  # 跳过不在途的索引
                            next_i += 1  # 递增

            it = _iter()  # 创建迭代器

    # written under a temporary name and moved into place at the end: an interrupted conversion never leaves a  # 先写临时文件再原子替换
    # truncated HDF5 under the final name (nor replaces a good one)  # 中断不会留下截断文件，也不会覆盖好文件
    tmp_h5 = out_h5.with_name(out_h5.name + ".tmp")  # 临时文件路径
    with h5py.File(tmp_h5, "w") as f:  # 以写模式打开临时 HDF5
        _write_file_attrs(  # 写入文件级属性
            f,  # 文件
            repo_or_root=repo_or_root,  # 仓库标识
            sample_keys=sample_keys,  # 样本键
            env_config=env_config,  # 环境配置
            action_layout=action_layout,  # 动作布局
            components=components,  # 分量
            stats_map=stats_map,  # 统计
        )

        data_grp = f.require_group("data")  # 获取或创建 data 组
        total_steps = 0  # 总帧数
        num_demos = 0  # demo 数量

        current_ep = None  # 当前回合索引
        writer: EpisodeWriter | None = None  # 当前 demo 写入器

        for idx, item in it:  # 遍历所有样本
            if "episode_index" not in item:  # 缺少回合索引
                raise KeyError(  # 抛出错误
                    f"Sample {idx} missing 'episode_index'. Keys: {sorted(item.keys())[:30]}",  # 错误信息
                )
            ei = item["episode_index"]  # 回合索引原值
            ei = int(ei.item()) if isinstance(ei, torch.Tensor) else int(ei)  # 统一转为整数

            if current_ep is None:  # 首个回合
                current_ep = ei  # 记录当前回合
                writer = EpisodeWriter(  # 创建写入器
                    data_grp,  # data 组
                    f"demo_{num_demos}",  # demo 名
                    total_dim=total_dim,  # 动作维度
                    components=components,  # 分量
                    comp_stats=stats_map,  # 统计
                    chunk_frames=block_size,  # 分块大小
                    compression=compression,  # 压缩
                    compression_opts=compression_opts,  # 压缩选项
                    no_images=no_images,  # 是否跳过图像
                )
            elif ei != current_ep:  # 回合切换
                steps = writer.finalize()  # type: ignore  # 结束上一 demo
                total_steps += steps  # 累计帧数
                num_demos += 1  # demo 计数加一
                current_ep = ei  # 更新当前回合
                writer = EpisodeWriter(  # 为新回合创建写入器
                    data_grp,  # data 组
                    f"demo_{num_demos}",  # demo 名
                    total_dim=total_dim,  # 动作维度
                    components=components,  # 分量
                    comp_stats=stats_map,  # 统计
                    chunk_frames=block_size,  # 分块大小
                    compression=compression,  # 压缩
                    compression_opts=compression_opts,  # 压缩选项
                    no_images=no_images,  # 是否跳过图像
                )

            # pass-through sample  # 透传样本
            sample = {}  # 构造样本字典
            if "action" in item:  # 有动作
                sample["action"] = item["action"]  # 透传动作
            if "reward" in item:  # 有奖励
                sample["reward"] = item["reward"]  # 透传奖励
            if "success" in item:  # 有成功标志
                sample["success"] = item["success"]  # 透传成功
            if "truncated" in item:  # 有截断标志
                sample["truncated"] = item["truncated"]  # 透传截断
            elif "failure" in item:  # 仅有失败标志
                with suppress(Exception):  # 忽略转换异常
                    sample["success"] = (~item["failure"].bool()).to(torch.bool)  # 失败取反作为成功
            sample.update(  # 合并所有观测字段
                {k: v for k, v in item.items() if str(k).startswith("obs.")},  # 过滤 obs. 前缀
            )

            writer.append(sample)  # type: ignore  # 追加样本

        if writer is not None:  # 还有未结束的 demo
            steps = writer.finalize()  # 结束写入
            total_steps += steps  # 累计帧数
            num_demos += 1  # demo 计数加一

        f.attrs["num_demos"] = num_demos  # 记录 demo 数
        data_grp.attrs["total"] = total_steps  # 记录总帧数
        f.create_group("mask")  # 创建 mask 组

    # external JSON (next to HDF5)  # 外部 JSON（与 HDF5 同目录）
    _write_external_action_config_json(  # 写出 action_config.json
        out_dir,  # 输出目录
        repo_or_root=repo_or_root,  # 仓库标识
        env_config=env_config,  # 环境配置
        action_layout=action_layout,  # 动作布局
        components=components,  # 分量
    )

    tmp_h5.replace(out_h5)  # the HDF5 appears only once it is complete  # 完成后原子替换
    tag = "(no-images)" if no_images else ""  # 标记是否无图像
    print(  # 打印完成信息
        f"[convert] Wrote HDF5 {tag} -> {out_h5} | demos={num_demos} | frames={total_steps} | backend={'auto' if used_be is None else used_be}",  # 输出统计
    )
