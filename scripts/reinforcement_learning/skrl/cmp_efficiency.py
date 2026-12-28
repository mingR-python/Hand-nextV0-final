"""对比 BC-T 与 PPO 效率策略：成功率 + 动作精简度。

效率训练的成功率评估没打印手指行程，这里补齐：
  · 手指累计行程（rad）
  · 物体轨迹抖动累计
  · 腕部路径长度

判定标准：成功率不能显著下降，且效率指标要下降才算改进。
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


def build_agent(env, device):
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
        done, info = False, {}
        wrist_path = 0.0
        prev_tcp = None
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
            _o, _r, term, trunc, info = raw_env.step(action)
            tcp = raw_env._last_obs["state"]["gripper"]["tcp_pos"].flatten().cpu().numpy()
            if prev_tcp is not None:
                wrist_path += float(np.linalg.norm(tcp - prev_tcp))
            prev_tcp = tcp
            done = bool(term) or bool(trunc)
        rows.append({
            "success": bool(info.get("success")),
            "finger": float(info.get("finger_travel", 0.0)),
            "jerk": float(info.get("obj_jerk", 0.0)),
            "wrist_path": wrist_path,
        })
    n = len(rows)
    ok = sum(r["success"] for r in rows)
    succ = [r for r in rows if r["success"]]
    return {
        "n": n, "success": ok, "rate": ok / n,
        "finger_all": float(np.mean([r["finger"] for r in rows])),
        "finger_ok": float(np.mean([r["finger"] for r in succ])) if succ else 0.0,
        "jerk_all": float(np.mean([r["jerk"] for r in rows])),
        "wrist_path": float(np.mean([r["wrist_path"] for r in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=str, default="best_agent.pt")
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--base-seed", type=int, default=120000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    raw_env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                               frame_stack=4, use_robust_ik=True,
                               residual_scale=args.residual_scale, efficiency_reward=True)
    env = wrap_env(raw_env, wrapper="auto")

    ckpt = next(iter(args.run_dir.rglob(args.checkpoint)), None)
    if ckpt is None:
        raise SystemExit(f"找不到 {args.checkpoint}")
    agent = build_agent(env, env.device)
    agent.load(str(ckpt))
    print(f"checkpoint: {ckpt.name}", flush=True)

    print(f"\n{'='*76}")
    print(f"效率对比（{args.episodes} 回合，同种子池）")
    print(f"{'='*76}")
    print(f"{'指标':<20} {'BC-T':>14} {'PPO':>14} {'变化':>14}")
    print(f"{'-'*76}")

    base = evaluate(raw_env, None, "zero", args.episodes, args.base_seed)
    ppo = evaluate(raw_env, agent, "policy", args.episodes, args.base_seed)
    env.close()

    def row(label, key, fmt="{:.3f}", pct=True):
        b, p = base[key], ppo[key]
        chg = (p - b) / b * 100 if b else 0.0
        flag = "  ✓" if (chg < -5 and "rate" not in key) else (
            "  ✗" if "rate" in key and chg < -3 else "")
        print(f"{label:<20} {fmt.format(b):>14} {fmt.format(p):>14} {chg:>12.1f}%{flag}")

    row("成功率", "rate", "{:.0%}")
    row("手指行程(全部)", "finger_all")
    row("手指行程(成功例)", "finger_ok")
    row("物体抖动", "jerk_all")
    row("腕部路径(m)", "wrist_path")

    print(f"{'='*76}\n")
    print("判读：")
    rate_drop = (ppo["rate"] - base["rate"]) * 100
    finger_gain = (ppo["finger_ok"] - base["finger_ok"]) / base["finger_ok"] * 100 if base["finger_ok"] else 0
    print(f"  成功率变化 {rate_drop:+.1f}pp，手指行程变化 {finger_gain:+.1f}%")
    if rate_drop > -3 and finger_gain < -5:
        print("  ✓ PPO 在成功率不降的前提下精简了手指动作 —— 真实改进")
    elif finger_gain < -5:
        print("  ~ 手指更省了，但成功率有损失 —— 需要权衡")
    else:
        print("  ✗ 效率没有改善，且成功率略降 —— 效率奖励未生效")
    print(f"{'='*76}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"bc_t": base, "ppo": ppo},
                                          indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
