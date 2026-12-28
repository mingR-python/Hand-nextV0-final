"""评估所有 checkpoint，找出残差策略是否在任何阶段超过 BC-T。

之前只评估了最终 checkpoint（150k）。但 PPO 训练可能中途到达最优然后过拟合——
`best_agent.pt` 就是按训练内回报选出的。这里统一在评估集上重测。

样本量说明：n=100 时二项标准差约 4pp，能可靠检测 8pp 以上的差异。
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import wrap_env
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler

from scripts.reinforcement_learning.skrl.models_v1 import PPOPolicyV1, PPOValueV1
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def build_agent(env, device, residual_scale: float):
    models = {
        "policy": PPOPolicyV1(env.observation_space, env.action_space, device, clip_actions=True),
        "value": PPOValueV1(env.observation_space, env.action_space, device),
    }
    cfg = copy.deepcopy(PPO_DEFAULT_CONFIG)
    cfg["rollouts"] = 1024
    cfg["mixed_precision"] = False
    cfg["state_preprocessor"] = RunningStandardScaler
    cfg["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
    cfg["value_preprocessor"] = RunningStandardScaler
    cfg["value_preprocessor_kwargs"] = {"size": 1, "device": device}
    return PPO(models=models, memory=RandomMemory(memory_size=1024, num_envs=1, device=device),
               cfg=cfg, observation_space=env.observation_space,
               action_space=env.action_space, device=device)


def evaluate(raw_env, agent, mode: str, episodes: int, base_seed: int) -> dict:
    rows = []
    for index in range(episodes):
        raw_env.episode_count = index % 3
        raw_env._forced_seed = base_seed + index
        raw_env.reset()
        done, info, steps, total = False, {}, 0, 0.0
        residual_mag = 0.0
        while not done:
            if mode == "zero":
                action = np.zeros(22, dtype=np.float32)
            else:
                vec = raw_env._obs_vector()
                with torch.no_grad():
                    states = torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)
                    pre = getattr(agent, "_state_preprocessor", None)
                    if pre is not None:
                        states = pre(states)
                    mean, _, _ = agent.policy.compute({"states": states}, role="policy")
                action = mean.squeeze(0).cpu().numpy()
                residual_mag += float(np.abs(action).mean())
            _o, reward, term, trunc, info = raw_env.step(action)
            total += float(reward)
            done = bool(term) or bool(trunc)
            steps += 1
        rows.append({"success": bool(info.get("success")), "return": total,
                     "push": float(info.get("max_push_m", 0.0)),
                     "class_id": int(info.get("class_id", -1)),
                     "residual": residual_mag / max(steps, 1)})
    n = len(rows)
    ok = sum(r["success"] for r in rows)
    by_class = {}
    for r in rows:
        by_class.setdefault(r["class_id"], []).append(r["success"])
    return {
        "n": n, "success": ok, "rate": ok / n,
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "mean_push": float(np.mean([r["push"] for r in rows])),
        "median_push": float(np.median([r["push"] for r in rows])),
        "mean_residual": float(np.mean([r["residual"] for r in rows])),
        "by_class": {c: [sum(v), len(v)] for c, v in by_class.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--residual-scales", nargs="+", type=float, required=True,
                        help="与 run-dirs 一一对应的 residual_scale")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=40000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    assert len(args.run_dirs) == len(args.residual_scales), "run-dirs 与 residual-scales 数量需一致"

    report = {}
    for run_dir, scale in zip(args.run_dirs, args.residual_scales):
        run_path = Path(run_dir)
        ckpts = sorted(run_path.rglob("agent_*.pt")) + sorted(run_path.rglob("best_agent.pt"))
        if not ckpts:
            print(f"跳过 {run_dir}：无 checkpoint")
            continue

        print(f"\n{'='*76}")
        print(f"{run_dir}  (residual_scale={scale})  找到 {len(ckpts)} 个 checkpoint")
        print(f"{'='*76}")

        raw_env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                                   frame_stack=4, use_robust_ik=True, residual_scale=scale)
        env = wrap_env(raw_env, wrapper="auto")
        device = env.device

        # BC-T 基线（每个 run 目录只需测一次）
        base = evaluate(raw_env, None, "zero", args.episodes, args.base_seed)
        print(f"  BC-T 基线        {base['success']:>3}/{base['n']} ({base['rate']:>5.0%})  "
              f"push={base['mean_push']*1000:>6.1f}mm", flush=True)
        report.setdefault(run_dir, {})["bc_t"] = base

        agent = build_agent(env, device, scale)
        for ckpt in ckpts:
            try:
                agent.load(str(ckpt))
            except Exception as exc:
                print(f"  {ckpt.name:<20} 加载失败: {type(exc).__name__}")
                continue
            out = evaluate(raw_env, agent, "policy", args.episodes, args.base_seed)
            delta = out["rate"] - base["rate"]
            report[run_dir][ckpt.name] = out
            print(f"  {ckpt.name:<20} {out['success']:>3}/{out['n']} ({out['rate']:>5.0%})  "
                  f"Δ={delta:>+6.0%}  push={out['mean_push']*1000:>6.1f}mm  "
                  f"res={out['mean_residual']:.3f}", flush=True)

        env.close()

    print(f"\n{'='*76}")
    print("汇总：是否存在任何 checkpoint 超过 BC-T？")
    print(f"{'='*76}")
    best = None
    for run_dir, entries in report.items():
        base_rate = entries["bc_t"]["rate"]
        for name, out in entries.items():
            if name == "bc_t":
                continue
            delta = out["rate"] - base_rate
            if best is None or delta > best[3]:
                best = (run_dir, name, out, delta)
    if best and best[3] > 0:
        print(f"  最佳: {best[1]} 在 {best[0]}  +{best[3]:.0%} "
              f"({best[2]['success']}/{best[2]['n']})")
    else:
        print(f"  没有任何 checkpoint 超过 BC-T（最佳 Δ={best[3]:+.0%}）" if best else "  无数据")
    print(f"{'='*76}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
