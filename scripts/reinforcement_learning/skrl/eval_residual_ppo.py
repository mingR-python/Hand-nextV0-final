"""评估 BC-T 残差 PPO：同一批布局下对比零残差与学习残差。"""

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

from scripts.reinforcement_learning.skrl.models import PPOPolicy, PPOValue
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def latest_checkpoint(root: Path) -> Path:
    files = sorted(root.rglob("agent_*.pt"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"no agent_*.pt under {root}")
    return files[-1]


def build_agent(env, device):
    models = {
        "policy": PPOPolicy(env.observation_space, env.action_space, device, clip_actions=True),
        "value": PPOValue(env.observation_space, env.action_space, device),
    }
    cfg = copy.deepcopy(PPO_DEFAULT_CONFIG)
    cfg["rollouts"] = 256
    cfg["mixed_precision"] = False
    cfg["learning_rate_scheduler"] = KLAdaptiveRL
    cfg["state_preprocessor"] = RunningStandardScaler
    cfg["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
    cfg["value_preprocessor"] = RunningStandardScaler
    cfg["value_preprocessor_kwargs"] = {"size": 1, "device": device}
    return PPO(
        models=models,
        memory=RandomMemory(memory_size=256, num_envs=1, device=device),
        cfg=cfg,
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )


def run_episodes(raw_env, env, agent, *, mode, count, base_seed):
    results = []
    for index in range(count):
        raw_env._forced_seed = base_seed + index  # 通过强制种子控制布局
        obs, _ = env.reset()  # 包装器不接受 seed
        total, steps, done = 0.0, 0, False
        residual_norm = 0.0
        info = {}
        while not done:
            if mode == "zero":
                action = torch.zeros(1, env.action_space.shape[0])
            else:
                states = obs
                pre = getattr(agent, "_state_preprocessor", None)
                if pre is not None:
                    states = pre(states)
                with torch.no_grad():
                    mean, _, _ = agent.policy.compute({"states": states}, role="policy")
                action = mean
                residual_norm += float(action.abs().mean())
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward[0])
            steps += 1
            done = bool(terminated[0]) or bool(truncated[0])
        results.append({
            "success": bool(info.get("success", False)),
            "lift_m": float(info.get("lift_m", 0.0)),
            "steps": steps,
            "return": total,
            "residual": residual_norm / max(steps, 1),
            "class_id": info.get("class_id"),
            "color_id": info.get("color_id"),
        })
    return results


def summarize(name, rows):
    n = len(rows)
    success = sum(row["success"] for row in rows)
    print(f"{name}: success={success}/{n} ({success / n:.0%}) "
          f"mean_lift={sum(row['lift_m'] for row in rows) / n:.3f}m "
          f"mean_steps={sum(row['steps'] for row in rows) / n:.1f} "
          f"mean_return={sum(row['return'] for row in rows) / n:.2f} "
          f"residual={sum(row['residual'] for row in rows) / n:.4f}", flush=True)
    for row in rows:
        print(f"   cls={row['class_id']} col={row['color_id']} success={row['success']} "
              f"lift={row['lift_m']:.3f} steps={row['steps']} ret={row['return']:.2f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--task", choices=("sorting_shape_color", "sorting_pick_place"), default="sorting_shape_color")
    parser.add_argument("--zero-only", action="store_true", help="只评估零残差 BC-T 基线，不加载 checkpoint")
    args = parser.parse_args()

    raw_env = ResidualGraspEnv(device="cpu", task=args.task)
    env = wrap_env(raw_env, wrapper="auto")
    if args.zero_only:  # 只评估 BC-T 基线
        try:
            summarize("zero residual (BC-T)", run_episodes(raw_env, env, None, mode="zero", count=args.episodes, base_seed=args.base_seed))
        finally:
            env.close()
        return

    if args.run_dir is None:
        raise SystemExit("--run-dir is required unless --zero-only is set")
    checkpoint = latest_checkpoint(args.run_dir)
    print("checkpoint:", checkpoint.name, flush=True)
    agent = build_agent(env, env.device)
    agent.load(str(checkpoint))
    summarize("zero residual (BC-T)", run_episodes(raw_env, env, agent, mode="zero", count=args.episodes, base_seed=args.base_seed))
    summarize("learned residual", run_episodes(raw_env, env, agent, mode="policy", count=args.episodes, base_seed=args.base_seed))
    env.close()


if __name__ == "__main__":
    main()
