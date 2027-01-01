"""Shared helpers for DexSuite SKRL scripts."""  # 模块文档字符串：DexSuite SKRL 脚本的共享辅助函数

from __future__ import annotations  # 启用延迟求值的类型注解

import re  # 导入正则表达式模块，用于解析检查点文件名
from pathlib import Path  # 导入 Path 类，用于处理文件路径
from typing import Any  # 导入 Any 类型，用于宽松的类型标注

import numpy as np  # 导入 NumPy 数值计算库
import torch  # 导入 PyTorch 深度学习库


def resolve_checkpoint_path(path: str) -> str:  # 定义解析检查点路径的函数
    """Accept a checkpoint file or run directory and return a concrete file."""  # 函数文档字符串：接受检查点文件或运行目录并返回具体文件路径
    checkpoint_path = Path(path)  # 把输入的字符串路径转成 Path 对象
    if checkpoint_path.is_file():  # 如果路径直接指向一个文件
        return str(checkpoint_path)  # 直接返回该文件的字符串路径

    ckpt_dir = checkpoint_path / "checkpoints"  # 否则拼接出 checkpoints 子目录
    if not ckpt_dir.is_dir():  # 如果 checkpoints 子目录不存在
        ckpt_dir = checkpoint_path  # 则把输入路径本身当作检查点目录

    best = ckpt_dir / "best_agent.pt"  # 拼接 best_agent.pt 检查点路径
    if best.exists():  # 如果存在最优代理检查点
        return str(best)  # 返回最优检查点路径

    candidates = list(ckpt_dir.glob("agent_*.pt"))  # 收集所有 agent_*.pt 形式的候选检查点
    if candidates:  # 如果存在候选检查点
        return str(max(candidates, key=_checkpoint_step))  # 返回训练步数最大的那个检查点

    for name in ("best_agent.pt", "agent.pt"):  # 遍历备选固定文件名
        candidate = ckpt_dir / name  # 拼接候选文件路径
        if candidate.exists():  # 如果候选文件存在
            return str(candidate)  # 返回该文件路径

    raise FileNotFoundError(f"Could not find a checkpoint under: {path}")  # 未找到任何检查点则抛出文件未找到异常


def _checkpoint_step(path: Path) -> int:  # 定义从检查点文件名解析训练步数的函数
    match = re.search(r"agent_(\d+)\.pt$", path.name)  # 用正则匹配文件名中的数字部分
    return int(match.group(1)) if match else -1  # 匹配成功则返回整数步数，否则返回 -1


def infer_policy_action_dim_from_checkpoint(path: str) -> int | None:  # 定义从检查点推断策略动作维度的函数
    """Try to read a PPO policy action dimension from a checkpoint."""  # 函数文档字符串：尝试从检查点读取 PPO 策略动作维度
    try:  # 尝试加载检查点
        data = torch.load(path, map_location="cpu", weights_only=True)  # 在 CPU 上仅加载权重加载检查点
    except (OSError, RuntimeError, ValueError):  # 捕获加载过程中可能出现的异常
        return None  # 加载失败则返回 None
    return _scan_policy_action_dim(data)  # 对加载出的数据递归扫描策略动作维度


def _scan_policy_action_dim(node: Any) -> int | None:  # 定义递归扫描策略动作维度的函数
    if not isinstance(node, dict):  # 如果当前节点不是字典
        return None  # 返回 None（无法扫描）
    log_std = node.get("log_std_parameter")  # 尝试取对数标准差参数
    if isinstance(log_std, torch.Tensor) and log_std.ndim == 1:  # 如果是一维张量
        return int(log_std.shape[0])  # 其长度即为动作维度
    for key, value in node.items():  # 遍历字典的键值对
        if isinstance(value, torch.Tensor) and value.ndim == 2 and key.endswith(  # 如果是二维张量且键以 .weight 结尾
            ".weight",
        ):
            return int(value.shape[0])  # 权重张量的第 0 维即为动作维度
    for value in node.values():  # 递归遍历所有子节点
        out = _scan_policy_action_dim(value)  # 递归调用自身扫描子节点
        if out is not None:  # 如果子节点扫描到结果
            return out  # 返回该结果
    return None  # 未找到则返回 None


def map_actions_tensor(  # 定义动作向量维度映射函数
    actions: torch.Tensor,  # 待映射的动作张量
    mode: str,  # 映射模式
    src_dim: int,  # 源动作维度
    dst_dim: int,  # 目标动作维度
) -> torch.Tensor:  # 返回映射后的动作张量
    """Map action vectors between compatible action dimensions."""  # 函数文档字符串：在兼容的动作维度之间映射动作向量
    if src_dim == dst_dim or mode == "none":  # 如果维度相同或模式为 none
        return actions  # 直接返回原始动作，无需映射

    if mode == "auto":  # 如果是自动模式
        if src_dim == dst_dim + 1:  # 若源维度比目标多 1
            mode = "trim_last"  # 切换为去掉末尾一维的模式
        elif dst_dim == src_dim + 1:  # 若目标维度比源多 1
            mode = "pad_zero_last"  # 切换为末尾补零的模式
        else:  # 维度差超过 1，无法自动映射
            raise RuntimeError(  # 抛出运行时异常
                f"Cannot auto map actions: ckpt_dim={src_dim} env_dim={dst_dim}",  # 错误信息包含源维与目标维
            )

    if mode == "trim_last":  # 如果是去掉末尾模式
        if src_dim <= dst_dim:  # 若源维度不大于目标维度则无法裁剪
            raise RuntimeError("trim_last requires src_dim > dst_dim")  # 抛出异常
        return actions[..., :dst_dim]  # 保留前 dst_dim 维，去掉多余末尾维度

    if mode == "pad_zero_last":  # 如果是末尾补零模式
        if src_dim >= dst_dim:  # 若源维度不小于目标维度则无法补零
            raise RuntimeError("pad_zero_last requires src_dim < dst_dim")  # 抛出异常
        pad = torch.zeros(  # 构造补零张量
            (*actions.shape[:-1], dst_dim - src_dim),  # 形状为原形状去掉末维再加上需要补的维度数
            device=actions.device,  # 使用与动作相同的设备
            dtype=actions.dtype,  # 使用与动作相同的数据类型
        )
        return torch.cat([actions, pad], dim=-1)  # 沿最后一维拼接动作与补零张量

    raise RuntimeError(f"Unknown action_map: {mode}")  # 未知映射模式则抛出异常


def as_action_tensor(actions_out: Any, device: torch.device) -> torch.Tensor:  # 定义从 agent.act 输出中提取动作张量的函数
    """Extract an action tensor from SKRL `agent.act` output."""  # 函数文档字符串：从 SKRL `agent.act` 输出中提取动作张量
    if isinstance(actions_out, tuple) and len(actions_out) >= 1:  # 如果输出是长度至少为 1 的元组
        actions_out = actions_out[0]  # 取元组第一个元素作为动作
    if isinstance(actions_out, dict):  # 如果输出是字典
        for key in ("actions", "action", "act"):  # 遍历可能的动作键名
            if key in actions_out:  # 如果该键存在
                actions_out = actions_out[key]  # 取出对应动作
                break  # 跳出循环
    if isinstance(actions_out, np.ndarray):  # 如果动作是 NumPy 数组
        return torch.as_tensor(actions_out, device=device, dtype=torch.float32)  # 转为指定设备上的 float32 张量
    if isinstance(actions_out, torch.Tensor):  # 如果动作是 torch 张量
        return actions_out.to(device=device, dtype=torch.float32)  # 转移到指定设备并转为 float32
    raise TypeError(f"Unsupported action output type: {type(actions_out)}")  # 其他类型则抛出类型异常
