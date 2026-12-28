"""用 BC-T 示范数据行为克隆预训练 PPO 策略（IL 预热）。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from torch.nn import functional as F

from scripts.reinforcement_learning.skrl.models import PPOPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/rl/bc_demos/demos.npz"))  # 示范数据
    parser.add_argument("--output", type=Path, default=Path("outputs/rl/bc_pretrain/policy.pt"))  # 输出权重
    parser.add_argument("--epochs", type=int, default=300)  # 训练轮数
    parser.add_argument("--batch", type=int, default=256)  # 批大小
    parser.add_argument("--lr", type=float, default=1e-3)  # 学习率
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")  # 设备
    args = parser.parse_args()

    data = np.load(args.input)  # 读取示范
    observations = torch.as_tensor(data["observations"], dtype=torch.float32)  # 观测
    actions = torch.as_tensor(data["actions"], dtype=torch.float32)  # 动作
    print(f"demos: obs={tuple(observations.shape)} actions={tuple(actions.shape)}", flush=True)  # 打印规模

    device = torch.device(args.device)  # 计算设备
    observation_space = spaces.Box(-np.inf, np.inf, (observations.shape[1],), np.float32)  # 观测空间
    action_space = spaces.Box(-np.inf, np.inf, (actions.shape[1],), np.float32)  # 动作空间
    model = PPOPolicy(observation_space, action_space, device, clip_actions=False)  # 与 PPO 相同的策略网络
    model.log_std_parameter.data.fill_(-2.0)  # 保存小探索噪声，避免 PPO 加载后 std=1
    model.to(device)  # 移到设备

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)  # 优化器
    count = len(observations)  # 样本数
    for epoch in range(1, args.epochs + 1):  # 逐轮训练
        permutation = torch.randperm(count)  # 打乱
        total, seen = 0.0, 0  # 累计损失
        for start in range(0, count, args.batch):  # 小批量
            index = permutation[start:start + args.batch]  # 批索引
            prediction = model.net(observations[index].to(device))  # 预测动作均值
            loss = F.mse_loss(prediction, actions[index].to(device))  # 行为克隆损失
            optimizer.zero_grad()  # 清梯度
            loss.backward()  # 反传
            optimizer.step()  # 更新
            total += float(loss) * len(index)  # 累计
            seen += len(index)  # 计数
        if epoch % 25 == 0 or epoch == 1:  # 定期打印
            print(f"epoch {epoch}: mse={total / seen:.6f}", flush=True)  # 打印损失

    args.output.parent.mkdir(parents=True, exist_ok=True)  # 创建目录
    torch.save(model.state_dict(), args.output)  # 保存 state_dict
    print(f"saved {args.output}", flush=True)  # 完成


if __name__ == "__main__":
    main()
