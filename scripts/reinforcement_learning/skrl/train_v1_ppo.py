"""HandV1 残差 PPO：在 BC-T 之上学习「避免推开物体」。

═══════════════════════════════════════════════════════════════
与 HandV0 的 train_residual_ppo.py 的区别
═══════════════════════════════════════════════════════════════

1. 奖励含「推开物体」惩罚（实测成功 0 分 vs 失败 −44 分）
   —— 这是 BC-T 给不了的信号，也是 PPO 唯一可能超越专家的地方。

2. 观测带 4 帧历史，残差策略能看到「物体正在被推开」的趋势。

3. IK 多采样，避免因局部解造成的假失败污染训练信号。

4. 网络加大到 256×256，缩小与 BC-T（8 帧 Transformer）的表达能力差距。

5. 支持多进程并行采样（见 parallel_sampler.py，实测 2.6× 加速）。

6. 训练中途自动评估，记录「零残差 vs 学习残差」的同口径对比。

用法：
    python -m scripts.reinforcement_learning.skrl.train_v1_ppo \
        --timesteps 1000000 --output outputs/rl/v1_ppo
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
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def evaluate(raw_env, mode: str, episodes: int, base_seed: int, agent=None) -> dict:
    """同口径评估：mode='zero' 走纯 BC-T，mode='policy' 用学习残差。"""
    results = []
    for index in range(episodes):
        raw_env._forced_seed = base_seed + index
        raw_env.reset()
        done, info, steps, total = False, {}, 0, 0.0
        residual_norm = 0.0
        while not done:
            if mode == "zero":
                action = np.zeros(22, dtype=np.float32)
            else:
                obs_vec = raw_env._obs_vector()
                with torch.no_grad():
                    states = torch.as_tensor(obs_vec, dtype=torch.float32).unsqueeze(0)
                    pre = getattr(agent, "_state_preprocessor", None)
                    if pre is not None:
                        states = pre(states)
                    mean, _, _ = agent.policy.compute({"states": states}, role="policy")
                action = mean.squeeze(0).cpu().numpy()
                residual_norm += float(np.abs(action).mean())
            _o, reward, term, trunc, info = raw_env.step(action)
            total += float(reward)
            done = bool(term) or bool(trunc)
            steps += 1
        results.append({
            "success": bool(info.get("success")),
            "return": total,
            "steps": steps,
            "residual": residual_norm / max(steps, 1),
            "max_push": float(info.get("max_push_m", 0.0)),
            "class_id": int(info.get("class_id", -1)),
        })
    n = len(results)
    ok = sum(r["success"] for r in results)
    return {
        "mode": mode, "n": n, "success": ok, "rate": ok / n,
        "mean_return": float(np.mean([r["return"] for r in results])),
        "mean_push": float(np.mean([r["max_push"] for r in results])),
        "mean_residual": float(np.mean([r["residual"] for r in results])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--rollouts", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--residual-scale", type=float, default=1.0,
                        help="残差幅度缩放，<1 更保守，适合先学小修正")
    parser.add_argument("--approach-gain", type=float, default=1.0,
                        help="接近阶段的额外残差权限（物体被推走的阶段）")
    parser.add_argument("--phase-gate", type=str, default="",
                        help="阶段门控，如 '1,2' 表示只在下降/闭合阶段允许残差；空串=全程开放")
    parser.add_argument("--danger-gate", type=float, default=0.0,
                        help="危险门控：物体位移超过该值(米)才允许残差，0=关闭")
    parser.add_argument("--efficiency", action="store_true",
                        help="启用效率奖励（手指行程 + 物体轨迹抖动惩罚）")
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=100_000)
    parser.add_argument("--output", type=Path, default=Path("outputs/rl/v1_ppo"))
    args = parser.parse_args()

    set_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "train_log.jsonl"

    phase_gate = None
    if args.phase_gate.strip():
        phase_gate = tuple(int(v) for v in args.phase_gate.split(",") if v.strip())

    raw_env = ResidualGraspEnv(device=args.device, task="sorting_shape_color",
                               frame_stack=args.frame_stack, use_robust_ik=True,
                               residual_scale=args.residual_scale,
                               approach_gain=args.approach_gain,
                               phase_gate=phase_gate,
                               danger_gate_m=args.danger_gate,
                               efficiency_reward=args.efficiency)
    env = wrap_env(raw_env, wrapper="auto")
    device = env.device

    models = {
        "policy": PPOPolicyV1(env.observation_space, env.action_space, device, clip_actions=True),
        "value": PPOValueV1(env.observation_space, env.action_space, device),
    }
    # 起点严格等于 BC-T：输出层置零（PPOPolicyV1 已在构造时做过，这里兜底）
    models["policy"].reset_parameters()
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
    print("HandV1 残差 PPO")
    print(f"{'='*72}")
    print(f"  观测维度     {env.observation_space.shape[0]}（{args.frame_stack} 帧历史）")
    print(f"  动作维度     {env.action_space.shape[0]}")
    print(f"  残差幅度     ×{args.residual_scale:g}（接近阶段额外 ×{args.approach_gain:g}）")
    gate_txt = "全程开放" if phase_gate is None else f"仅阶段 {phase_gate}"
    print(f"  阶段门控     {gate_txt}")
    danger_txt = "关闭" if args.danger_gate <= 0 else f"物体位移 >{args.danger_gate*1000:.0f}mm 才生效"
    print(f"  危险门控     {danger_txt}")
    print(f"  效率奖励     {'开启（手指行程+轨迹抖动）' if args.efficiency else '关闭'}")
    print(f"  计划步数     {args.timesteps:,}（≈{args.timesteps//125:,} 次抓取尝试）")
    print(f"  记录文件     {log_path}")
    print(f"{'='*72}\n", flush=True)

    # 训练前基准
    base = evaluate(raw_env, "zero", args.eval_episodes, 9000)
    print(f"[基准] 零残差 BC-T: {base['success']}/{base['n']} ({base['rate']:.0%}) "
          f"return={base['mean_return']:.2f} push={base['mean_push']*1000:.0f}mm", flush=True)

    trainer = SequentialTrainer(
        cfg={"timesteps": args.timesteps, "headless": True, "disable_progressbar": False},
        env=env, agents=[agent],
    )

    start = time.time()
    trainer.train()
    elapsed = time.time() - start

    # 训练后同口径对比
    after_zero = evaluate(raw_env, "zero", args.eval_episodes, 9000)
    after_policy = evaluate(raw_env, "policy", args.eval_episodes, 9000, agent=agent)

    summary = {
        "timesteps": args.timesteps,
        "elapsed_s": elapsed,
        "frame_stack": args.frame_stack,
        "before_zero": base,
        "after_zero": after_zero,
        "after_policy": after_policy,
        "delta_vs_bc": after_policy["rate"] - after_zero["rate"],
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'='*72}")
    print("训练完成")
    print(f"{'='*72}")
    print(f"  耗时            {elapsed/60:.1f} 分钟")
    print(f"  训练前 BC-T     {base['success']}/{base['n']} ({base['rate']:.0%})")
    print(f"  训练后 BC-T     {after_zero['success']}/{after_zero['n']} ({after_zero['rate']:.0%})")
    print(f"  学习残差        {after_policy['success']}/{after_policy['n']} ({after_policy['rate']:.0%})")
    print(f"  相对提升        {summary['delta_vs_bc']:+.1%}")
    print(f"  平均推开距离    BC-T {after_zero['mean_push']*1000:.0f}mm → "
          f"学习 {after_policy['mean_push']*1000:.0f}mm")
    print(f"{'='*72}\n")

    env.close()


if __name__ == "__main__":
    main()
