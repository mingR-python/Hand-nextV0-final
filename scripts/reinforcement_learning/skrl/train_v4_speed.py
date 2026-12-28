"""HandV1 v4：PPO 学习每阶段的时长，在保证成功率的前提下提速。

═══════════════════════════════════════════════════════════════
为什么这次不同（有实测支撑）
═══════════════════════════════════════════════════════════════

前三次尝试（空间残差）全部打平/劣化，根因是动作空间够不着：
  · 需要修 40–380mm，残差只有 ±2cm
  · 加性残差只能让动作变大，不能变简

本方向换了维度 —— 时间：
  · `probe_energy.py`：动作幅度 ×0.9 → 成功率 67%→0%，无冗余
  · `probe_speed.py`：整体时长 ×0.8 → 提速 14%，成功率不变，有冗余

动作空间：5 维（每个阶段的时长倍数），直接作用于已确认有冗余的维度。

═══════════════════════════════════════════════════════════════
奖励
═══════════════════════════════════════════════════════════════

  成功       +100（与 v2 一致，绝对主导）
  提速       +40 × (压缩比例 / 最大压缩)
  每步时间   −0.02（直接鼓励短回合）
  → 策略的最优解是「成功且尽量快」，而不是牺牲成功换速度
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

from scripts.reinforcement_learning.skrl.models_v1 import PPOPolicyV1, PPOValueV1
from scripts.reinforcement_learning.skrl.time_scaled_env import (
    ACTION_DIM, MAX_SPEEDUP, TimeScaledGraspEnv,
)


def evaluate(raw_env, agent, mode: str, episodes: int, base_seed: int,
             fixed_speed: float = 0.0) -> dict:
    results = []
    for index in range(episodes):
        raw_env.episode_count = index % 3
        raw_env._forced_seed = base_seed + index
        raw_env.reset()
        done, info, steps = False, {}, 0
        while not done:
            if mode == "zero":
                action = np.full(ACTION_DIM, fixed_speed, dtype=np.float32)
            else:
                vec = raw_env._obs_vector()
                with torch.no_grad():
                    states = torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)
                    pre = getattr(agent, "_state_preprocessor", None)
                    if pre is not None:
                        states = pre(states)
                    mean, _, _ = agent.policy.compute({"states": states}, role="policy")
                action = mean.squeeze(0).cpu().numpy()
            _o, reward, term, trunc, info = raw_env.step(action)
            done = bool(term) or bool(trunc)
            steps += 1
        results.append({
            "success": bool(info.get("success")),
            "total_steps": int(info.get("total_steps", 0)),
            "speedup": float(info.get("speedup", 0.0)),
            "return": float(reward),
        })
    n = len(results)
    ok = sum(r["success"] for r in results)
    succ = [r for r in results if r["success"]]
    return {
        "n": n, "success": ok, "rate": ok / n,
        "mean_steps": float(np.mean([r["total_steps"] for r in results])),
        "mean_speedup": float(np.mean([r["speedup"] for r in results])),
        "steps_ok": float(np.mean([r["total_steps"] for r in succ])) if succ else 0.0,
        "speedup_ok": float(np.mean([r["speedup"] for r in succ])) if succ else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--rollouts", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("outputs/rl/v4speed"))
    args = parser.parse_args()

    set_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    raw_env = TimeScaledGraspEnv(device=args.device, frame_stack=args.frame_stack)
    env = wrap_env(raw_env, wrapper="auto")
    device = env.device

    models = {
        "policy": PPOPolicyV1(env.observation_space, env.action_space, device, clip_actions=True),
        "value": PPOValueV1(env.observation_space, env.action_space, device),
    }
    # 起点 = 原速（不加速也不减速）
    torch.nn.init.zeros_(models["policy"].net[-2].weight)
    torch.nn.init.zeros_(models["policy"].net[-2].bias)
    models["policy"].log_std_parameter.data.fill_(-2.0)

    memory = RandomMemory(memory_size=args.rollouts, num_envs=1, device=device)
    cfg = copy.deepcopy(PPO_DEFAULT_CONFIG)
    cfg["rollouts"] = args.rollouts
    cfg["learning_epochs"] = 10
    cfg["mini_batches"] = 16
    cfg["discount_factor"] = 0.99
    cfg["lambda"] = 0.95
    cfg["learning_rate"] = args.lr
    cfg["learning_rate_scheduler"] = KLAdaptiveRL
    cfg["learning_rate_scheduler_kwargs"] = {"kl_threshold": 0.008}
    cfg["grad_norm_clip"] = 0.5
    cfg["ratio_clip"] = 0.15
    cfg["value_clip"] = 0.2
    cfg["clip_predicted_values"] = True
    cfg["entropy_loss_scale"] = 0.002
    cfg["value_loss_scale"] = 1.0
    cfg["mixed_precision"] = False
    cfg["state_preprocessor"] = RunningStandardScaler
    cfg["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
    cfg["value_preprocessor"] = RunningStandardScaler
    cfg["value_preprocessor_kwargs"] = {"size": 1, "device": device}
    cfg["experiment"]["directory"] = str(args.output)
    cfg["experiment"]["write_interval"] = 500
    cfg["experiment"]["checkpoint_interval"] = 50_000

    agent = PPO(models=models, memory=memory, cfg=cfg,
                observation_space=env.observation_space,
                action_space=env.action_space, device=device)

    print(f"\n{'='*72}")
    print("HandV1 v4 —— 时间维度优化（PPO 学每阶段时长）")
    print(f"{'='*72}")
    print(f"  观测维度     {env.observation_space.shape[0]}（{args.frame_stack} 帧）")
    print(f"  动作维度     {ACTION_DIM}（每阶段时长倍数）")
    print(f"  最大压缩     {MAX_SPEEDUP:.0%}")
    print(f"  计划步数     {args.timesteps:,}（≈{args.timesteps//125:,} 次抓取）")
    print(f"{'='*72}\n", flush=True)

    base = evaluate(raw_env, None, "zero", args.eval_episodes, 160000)
    print(f"[基线] 原速: {base['success']}/{base['n']} ({base['rate']:.0%})  "
          f"步数 {base['mean_steps']:.0f}", flush=True)

    trainer = SequentialTrainer(
        cfg={"timesteps": args.timesteps, "headless": True},
        env=env, agents=[agent],
    )
    start = time.time()
    trainer.train()
    elapsed = time.time() - start

    # 同口径评估
    after_zero = evaluate(raw_env, None, "zero", args.eval_episodes, 160000)
    after_fixed80 = evaluate(raw_env, None, "zero", args.eval_episodes, 160000, fixed_speed=0.8)
    after_policy = evaluate(raw_env, agent, "policy", args.eval_episodes, 160000)

    summary = {
        "timesteps": args.timesteps, "elapsed_s": elapsed,
        "baseline": base, "fixed_0.8": after_fixed80,
        "after_policy": after_policy,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'='*72}")
    print("训练完成")
    print(f"{'='*72}")
    print(f"  耗时          {elapsed/60:.1f} 分钟")
    print(f"  原速(BC-T)    {base['success']}/{base['n']} ({base['rate']:.0%})  "
          f"{base['mean_steps']:.0f} 步")
    print(f"  固定提速0.8   {after_fixed80['success']}/{after_fixed80['n']} "
          f"({after_fixed80['rate']:.0%})  {after_fixed80['mean_steps']:.0f} 步")
    print(f"  PPO 学时长    {after_policy['success']}/{after_policy['n']} "
          f"({after_policy['rate']:.0%})  {after_policy['mean_steps']:.0f} 步")
    print(f"{'-'*72}")
    d_rate = after_policy["rate"] - base["rate"]
    d_speed = (base["mean_steps"] - after_policy["mean_steps"]) / base["mean_steps"]
    print(f"  相对 BC-T:    成功率 {d_rate:+.0%}   提速 {d_speed:+.0%}")
    print(f"{'='*72}\n")

    env.close()


if __name__ == "__main__":
    main()
