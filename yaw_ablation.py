"""决定性消融：PPO 偏航策略是否优于"固定偏航"规则？

用与 outputs/today02/ppo_small/pairs.jsonl 完全相同的评估种子
（240000..240119）和相同的类别轮换，比较四条策略：

  fixed0   永远 0°
  fixed+35 永远 +35°
  fixed-35 永远 −35°
  ppo      训练得到的 argmax 策略

同时按抓取阶段记录目标物体水平位移（接近/下降/闭合/抬升/保持），
并区分「接触前」位移，用来回答碰撞是否真的减少，而不是只看成功率。

判据：若 PPO 不优于最好的固定规则，则继续训练该动作空间是无收益的。
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv
from yaw_ppo import ANGLES, network

POLICIES = (("fixed0", 0.0), ("fixed+35", 35.0), ("fixed-35", -35.0), ("ppo", None))


def run_one(env, seed, cls, actor, device, yaw):
    """跑一次单件抓取；yaw=None 时由 PPO actor 决策。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    env.episode_count = cls
    env.yaw_deg = 0.0
    env.reset(seed=seed)
    chosen = float(yaw) if yaw is not None else 0.0
    if actor is not None:
        x, y = map(float, env.origin[:2])
        state = [(x - .4) * 5, y * 5, (math.hypot(x, y) - .4) * 5, *[float(cls == i) for i in range(3)]]
        with torch.no_grad():
            logits = actor(torch.tensor(state, device=device))
            chosen = ANGLES[int(Categorical(logits=logits).probs.argmax())]
    if chosen:
        env.set_yaw(chosen)
    target = np.asarray(env.obj_initial_xy).reshape(-1).tolist()
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    ik_failures = 0
    phase_push, phase_pre_push = {}, {}
    while True:
        _, _, term, trunc, info = env.step(zero)
        ik_failures += int(not info["ik_ok"])
        phase = act.SCHEDULE[min(env.step_idx - 1, len(act.SCHEDULE) - 1)][0]
        phase_push[phase] = max(phase_push.get(phase, 0.0), float(info["push_m"]))
        contacts = int(info["contacts"])
        opposed = bool(contacts & 1 and contacts & (2 | 4 | 8))
        if not opposed:  # 接触前：这才是「机械臂撞物」的位移
            phase_pre_push[phase] = max(phase_pre_push.get(phase, 0.0), float(info["push_m"]))
        if term or trunc:
            break
    return {
        "seed": seed, "cls": cls, "yaw": chosen, "target": target,
        "success": bool(info["success"]), "steps": int(env.step_idx),
        "push": float(info["max_push_m"]), "ik_failures": ik_failures,
        "phase_push": {str(k): round(v, 6) for k, v in sorted(phase_push.items())},
        "phase_pre_push": {str(k): round(v, 6) for k, v in sorted(phase_pre_push.items())},
    }


def mcnemar(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) / 2 ** n for k in range(min(wins, losses) + 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("outputs/today02/ppo_small/yaw_6.pt"))
    parser.add_argument("--pairs", type=int, default=120)
    parser.add_argument("--base-seed", type=int, default=240000)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--sim", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=False)
    payload = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if tuple(payload["angles"]) != ANGLES:
        raise ValueError("checkpoint angles mismatch")
    actor = network(len(ANGLES)).to(args.device)
    actor.load_state_dict(payload["actor"])
    actor.eval()

    env = ResidualGraspEnv(device=args.sim)
    try:
        rows = {name: [] for name, _ in POLICIES}
        with (args.out / "ablation.jsonl").open("x", buffering=1) as log:
            for i in range(args.pairs):
                seed, cls = args.base_seed + i, i % 3
                record = {}
                for name, yaw in POLICIES:
                    row = run_one(env, seed, cls, actor if yaw is None else None, args.device, yaw)
                    rows[name].append(row)
                    record[name] = row
                record["matched"] = all(
                    np.allclose(record["fixed0"]["target"], record[name]["target"], atol=.001, rtol=0)
                    for name, _ in POLICIES
                )
                print(json.dumps(record, allow_nan=False), file=log)
                if (i + 1) % 20 == 0:
                    print("pairs", i + 1, {n: sum(r["success"] for r in rows[n]) for n, _ in POLICIES}, flush=True)
        summary = {"pairs": args.pairs, "checkpoint": str(args.checkpoint), "policies": {}}
        for name, _ in POLICIES:
            data = rows[name]
            summary["policies"][name] = {
                "success": sum(r["success"] for r in data),
                "steps_mean": round(float(np.mean([r["steps"] for r in data])), 2),
                "push_mean_mm": round(float(np.mean([r["push"] for r in data])) * 1000, 3),
                "pre_push_mean_mm": round(float(np.mean(
                    [max(r["phase_pre_push"].values(), default=0.0) for r in data])) * 1000, 3),
            }
        ppo = {r["seed"]: r for r in rows["ppo"]}
        for name, _ in POLICIES:
            if name == "ppo":
                continue
            other = {r["seed"]: r for r in rows[name]}
            wins = sum(ppo[s]["success"] and not other[s]["success"] for s in ppo)
            losses = sum(other[s]["success"] and not ppo[s]["success"] for s in ppo)
            summary["policies"]["ppo"].setdefault("vs", {})[name] = {
                "wins": wins, "losses": losses, "p": mcnemar(wins, losses),
            }
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
