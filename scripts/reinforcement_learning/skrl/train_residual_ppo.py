"""在 BC-T 轨迹上训练残差 PPO（残差初始为 0，等价于纯 BC-T）。"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

from scripts.reinforcement_learning.skrl.models import PPOPolicy, PPOValue
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=20000)  # 训练步数
    parser.add_argument("--rollouts", type=int, default=256)  # 每次 rollout 步数
    parser.add_argument("--lr", type=float, default=3e-4)  # 学习率
    parser.add_argument("--seed", type=int, default=0)  # 随机种子
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")  # 设备
    parser.add_argument("--output", type=Path, default=Path("outputs/rl/residual_ppo"))  # 实验目录
    parser.add_argument("--phase-gate", type=int, nargs="*", default=None,
                        help="only allow residual in listed phases; use 1 2 for descent/closing")
    parser.add_argument("--efficiency-reward", action="store_true",
                        help="also penalize finger travel and held-object jerk, below success reward")
    args = parser.parse_args()

    set_seed(args.seed)  # 固定随机种子
    args.output.mkdir(parents=True, exist_ok=False)  # 实验目录必须是新目录，避免覆盖已有 checkpoint
    raw_env = ResidualGraspEnv(device=args.device, phase_gate=tuple(args.phase_gate) if args.phase_gate is not None else None,
                               efficiency_reward=args.efficiency_reward)  # 残差抓取环境
    env = wrap_env(raw_env, wrapper="auto")  # skrl 包装
    device = env.device

    models = {
        "policy": PPOPolicy(env.observation_space, env.action_space, device, clip_actions=True),
        "value": PPOValue(env.observation_space, env.action_space, device),
    }
    # 关键：初始残差恒为 0，策略起点严格等于 BC-T。
    last = models["policy"].net[-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    models["policy"].log_std_parameter.data.fill_(-2.0)  # 小探索噪声（std≈0.135）

    memory = RandomMemory(memory_size=args.rollouts, num_envs=1, device=device)
    cfg = copy.deepcopy(PPO_DEFAULT_CONFIG)
    cfg["rollouts"] = args.rollouts
    cfg["learning_epochs"] = 8
    cfg["mini_batches"] = 8
    cfg["discount_factor"] = 0.99
    cfg["lambda"] = 0.95
    cfg["learning_rate"] = args.lr
    cfg["learning_rate_scheduler"] = KLAdaptiveRL
    cfg["learning_rate_scheduler_kwargs"] = {"kl_threshold": 0.01}
    cfg["grad_norm_clip"] = 1.0
    cfg["ratio_clip"] = 0.2
    cfg["value_clip"] = 0.2
    cfg["clip_predicted_values"] = True
    cfg["entropy_loss_scale"] = 0.001
    cfg["value_loss_scale"] = 1.0
    cfg["mixed_precision"] = False
    cfg["state_preprocessor"] = RunningStandardScaler
    cfg["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
    cfg["value_preprocessor"] = RunningStandardScaler
    cfg["value_preprocessor_kwargs"] = {"size": 1, "device": device}
    cfg["experiment"]["directory"] = str(args.output)
    cfg["experiment"]["write_interval"] = 100
    cfg["experiment"]["checkpoint_interval"] = 2000

    agent = PPO(
        models=models,
        memory=memory,
        cfg=cfg,
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )
    trainer = SequentialTrainer(cfg={"timesteps": args.timesteps, "headless": True}, env=env, agents=[agent])
    trainer.train()
    env.close()


if __name__ == "__main__":
    main()
