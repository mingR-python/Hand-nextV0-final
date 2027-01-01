"""读取本地抓取示范并运行小型行为克隆训练。"""
# 模块级中文释义：读取本地抓取示范并运行小型行为克隆训练。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import json  # JSON 序列化
from itertools import combinations  # 组合生成
from pathlib import Path  # 路径操作

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算
from torch.nn import functional as F  # 神经网络函数式接口
from torch.utils.data import DataLoader, TensorDataset  # 数据加载器与张量数据集

from dexsuite.environments.single.sorting.grasp_data import (  # 导入示范数据模块
    ACTION_SIZE,  # 动作维度
    OBSERVATION_SIZE,  # 观测维度
    SCHEMA_VERSION,  # 示范文件格式版本号
    load_episode,  # 加载示范的函数
    make_grasp_policy,  # 构建抓取策略网络的函数
)
from dexsuite.environments.single.sorting.layout import CLASSES  # 物体类别定义


def split_episodes(entries):
    """按场景种子划分训练和验证，并要求两边均覆盖三类。"""
    classes = set(range(len(CLASSES)))  # 完整类别集合
    seeds = sorted({entry["seed"] for entry in entries}, reverse=True)  # 去重种子并降序排序
    for held_count in range(1, min(len(CLASSES), len(seeds) - 1) + 1):  # 逐验证集大小尝试
        for held in combinations(seeds, held_count):  # 枚举验证种子组合
            train = [entry for entry in entries if entry["seed"] not in held]  # 训练集
            valid = [entry for entry in entries if entry["seed"] in held]  # 验证集
            if {row["class_id"] for row in train} == {row["class_id"] for row in valid} == classes:  # 两边均覆盖三类
                return train, valid  # 返回划分
    raise ValueError("示范回合不足以按随机种子划分出均覆盖三类的训练集和验证集。")  # 无法划分则报错


def _load_split(root, entries):
    observations, actions = [], []  # 观测与动作列表
    for entry in entries:  # 逐条目加载
        filename = entry["file"]  # 文件名
        path = root / filename  # 完整路径
        if path.parent != root or path.suffix != ".npz":  # 路径必须位于根目录且为 npz
            raise ValueError("清单中的示范文件必须位于数据集根目录。")  # 否则报错
        episode = load_episode(path)  # 加载示范
        if episode["seed"].item() != entry["seed"] or episode["class_id"].item() != entry["class_id"]:  # 元数据不一致
            raise ValueError(f"示范 {filename} 的元数据和清单不一致。")  # 报错
        observations.append(episode["observations"])  # 追加观测
        actions.append(episode["actions"])  # 追加动作
    return torch.from_numpy(np.concatenate(observations)), torch.from_numpy(np.concatenate(actions))  # 拼接并转张量


def _joint_mae(model, dataset, x_mean, x_scale, y_mean, y_scale, device):
    """以单样本前向计算验证集的关节角平均绝对误差。"""
    error = 0.0  # 误差累加器
    model.eval()  # 切换评估模式
    with torch.inference_mode():  # 推理模式
        for x, y in DataLoader(dataset, batch_size=1):  # 单样本遍历
            pred = model((x.to(device) - x_mean) / x_scale) * y_scale + y_mean  # 归一化前向再反归一化
            error += F.l1_loss(pred, y.to(device)).item()  # 累加 L1 误差
    return error / len(dataset)  # 返回平均误差


def run(root: Path, output: Path, steps: int, device: torch.device) -> dict:
    """从实际示范学习专家动作，并复载权重核对验收结果。"""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))  # 读取清单
    if (  # 校验数据版本与维度
        manifest["schema_version"], manifest["observation_size"], manifest["action_size"]  # 清单字段
    ) != (SCHEMA_VERSION, OBSERVATION_SIZE, ACTION_SIZE):  # 与代码定义不一致
        raise ValueError("此训练入口无法读取该版本的示范数据。")  # 报错

    train_entries, valid_entries = split_episodes(manifest["episode_files"])  # 划分训练与验证
    train_x, train_y = _load_split(root, train_entries)  # 加载训练数据
    valid_x, valid_y = _load_split(root, valid_entries)  # 加载验证数据
    train = TensorDataset(train_x, train_y)  # 训练张量数据集
    validation = TensorDataset(valid_x, valid_y)  # 验证张量数据集
    x_mean = train_x.mean(0).to(device)  # 输入均值
    x_scale = train_x.std(0, unbiased=False).clamp_min(0.01).to(device)  # 输入标准差（下限 0.01）
    y_mean = train_y.mean(0).to(device)  # 输出均值
    y_scale = train_y.std(0, unbiased=False).clamp_min(0.01).to(device)  # 输出标准差（下限 0.01）

    torch.manual_seed(0)  # 固定随机种子
    model = make_grasp_policy().to(device)  # 构建策略网络
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Adam 优化器
    initial_mae = _joint_mae(model, validation, x_mean, x_scale, y_mean, y_scale, device)  # 训练前验证误差
    loader = DataLoader(train, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(0))  # 训练数据加载器
    losses = []  # 损失列表
    model.train()  # 切换训练模式
    while len(losses) < steps:  # 直到达到目标步数
        for x, y in loader:  # 遍历批次
            x, y = x.to(device), y.to(device)  # 搬到设备
            prediction = model((x - x_mean) / x_scale)  # 归一化前向
            loss = F.mse_loss(prediction, (y - y_mean) / y_scale)  # 归一化均方误差
            if not torch.isfinite(loss):  # 损失非有限
                raise RuntimeError("训练损失出现非有限值。")  # 报错
            optimizer.zero_grad(set_to_none=True)  # 清零梯度
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数
            losses.append(loss.detach().item())  # 记录损失
            if len(losses) == steps:  # 达到步数
                break  # 退出内层循环

    output.mkdir(parents=True, exist_ok=True)  # 创建输出目录
    checkpoint = output / "grasp_policy.pt"  # 权重文件路径
    torch.save({  # 保存权重与归一化统计
        "model": model.state_dict(),  # 模型参数
        "observation_mean": x_mean,  # 输入均值
        "observation_scale": x_scale,  # 输入标准差
        "action_mean": y_mean,  # 输出均值
        "action_scale": y_scale,  # 输出标准差
        "action_low": torch.tensor(manifest["action_low"]),  # 动作下限
        "action_high": torch.tensor(manifest["action_high"]),  # 动作上限
        "joint_order": manifest["joint_order"],  # 关节顺序
        "schema_version": SCHEMA_VERSION,  # 格式版本
    }, checkpoint)  # 保存到文件
    saved = torch.load(checkpoint, map_location=device, weights_only=True)  # 复载权重
    loaded_model = make_grasp_policy().to(device)  # 构建新模型
    loaded_model.load_state_dict(saved["model"])  # 加载参数
    final_mae = _joint_mae(  # 复载后验证误差
        loaded_model, validation, saved["observation_mean"], saved["observation_scale"],  # 模型、数据集与统计量
        saved["action_mean"], saved["action_scale"], device,  # 其余统计量与设备
    )
    if not np.isfinite(final_mae):  # 误差非有限
        raise RuntimeError("复载模型后的验证误差出现非有限值。")  # 报错

    window = min(64, steps)  # 损失窗口大小
    report = {  # 组装报告字典
        "schema_version": SCHEMA_VERSION,  # 格式版本
        "device": str(device),  # 设备
        "parameters": sum(item.numel() for item in model.parameters()),  # 参数量
        "batch_size": 1,  # 批次大小
        "optimizer_steps": steps,  # 优化步数
        "train_episodes": [row["file"] for row in train_entries],  # 训练回合文件
        "validation_episodes": [row["file"] for row in valid_entries],  # 验证回合文件
        "train_frames": len(train),  # 训练帧数
        "validation_frames": len(validation),  # 验证帧数
        "first_loss_window_mean": float(np.mean(losses[:window])),  # 起始窗口平均损失
        "last_loss_window_mean": float(np.mean(losses[-window:])),  # 末尾窗口平均损失
        "validation_mae_before_rad": initial_mae,  # 训练前验证误差
        "validation_mae_after_rad": final_mae,  # 训练后验证误差
        "checkpoint_reloaded": True,  # 是否复载校验
    }
    (output / "training_summary.json").write_text(  # 写训练摘要 JSON
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",  # 序列化内容
    )
    print(f"完成 {steps} 次优化，验证集关节角平均绝对误差 {initial_mae:.4f} → {final_mae:.4f} 弧度。")  # 打印结果
    return report  # 返回报告


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)  # 参数解析器
    parser.add_argument("dataset", type=Path, help="包含示范清单的本地目录")  # 数据集目录参数
    parser.add_argument("--output", type=Path, help="模型和训练报告的本地保存目录")  # 输出目录参数
    parser.add_argument("--steps", type=int, default=512, help="单样本优化步数")  # 优化步数参数
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="训练设备")  # 设备参数
    args = parser.parse_args()  # 解析参数
    if args.steps < 1:  # 步数必须为正
        parser.error("优化步数应为正整数。")  # 否则报错
    if args.device == "cuda" and not torch.cuda.is_available():  # CUDA 不可用
        parser.error("未检测到 CUDA。")  # 报错
    run(args.dataset, args.output or (args.dataset / "training_check"), args.steps, torch.device(args.device))  # 运行


if __name__ == "__main__":  # 作为主程序执行
    main()  # 调用主函数
