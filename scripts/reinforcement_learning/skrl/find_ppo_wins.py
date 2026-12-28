"""找出「BC-T 失败但学习残差成功」的真实样本。

这是「PPO 变好」的唯一有效证据形式：
不是平均分高 2pp（那是噪声），而是在同一场景下
BC-T 必然失败、残差策略稳定成功。

同时统计反方向（BC-T 成功、残差失败），
用 McNemar 检验判断差异是否真实。

用法：
    python -m scripts.reinforcement_learning.skrl.find_ppo_wins \
        --run-dir outputs/rl/v1_scalea --residual-scale 3.0 \
        --checkpoint agent_100000.pt --episodes 120
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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


def run_once(raw_env, agent, class_id: int, seed: int, use_policy: bool) -> dict:
    """固定 (类别, 种子) 跑一次，返回结果。"""
    raw_env.episode_count = class_id
    raw_env._forced_seed = seed
    raw_env.reset()
    done, info, steps = False, {}, 0
    residual_sum = 0.0
    while not done:
        if use_policy:
            vec = raw_env._obs_vector()
            with torch.no_grad():
                states = torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)
                pre = getattr(agent, "_state_preprocessor", None)
                if pre is not None:
                    states = pre(states)
                mean, _, _ = agent.policy.compute({"states": states}, role="policy")
            action = mean.squeeze(0).cpu().numpy()
            residual_sum += float(np.abs(action).mean())
        else:
            action = np.zeros(22, dtype=np.float32)
        _o, _r, term, trunc, info = raw_env.step(action)
        done = bool(term) or bool(trunc)
        steps += 1
    return {
        "success": bool(info.get("success")),
        "push": float(info.get("max_push_m", 0.0)),
        "steps": steps,
        "residual": residual_sum / max(steps, 1),
    }


def mcnemar(b: int, c: int) -> float:
    """McNemar 精确检验（配对二分类），返回双侧 p 值。"""
    n = b + c
    if n == 0:
        return 1.0
    # 精确二项检验 p=0.5
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return min(1.0, p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--residual-scale", type=float, default=3.0)
    parser.add_argument("--checkpoint", type=str, default="agent_100000.pt")
    parser.add_argument("--episodes", type=int, default=90, help="每个类别的样本数")
    parser.add_argument("--base-seed", type=int, default=50000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    raw_env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                               frame_stack=4, use_robust_ik=True,
                               residual_scale=args.residual_scale)
    env = wrap_env(raw_env, wrapper="auto")

    ckpt = next(iter(args.run_dir.rglob(args.checkpoint)), None)
    if ckpt is None:
        raise SystemExit(f"找不到 {args.checkpoint} 在 {args.run_dir}")
    agent = build_agent(env, env.device)
    agent.load(str(ckpt))
    print(f"checkpoint: {ckpt}", flush=True)

    pairs = []
    for class_id in range(3):
        for index in range(args.episodes):
            seed = args.base_seed + index
            base = run_once(raw_env, agent, class_id, seed, use_policy=False)
            ppo = run_once(raw_env, agent, class_id, seed, use_policy=True)
            pairs.append({
                "class_id": class_id, "seed": seed,
                "bc_success": base["success"], "ppo_success": ppo["success"],
                "bc_push": base["push"], "ppo_push": ppo["push"],
                "ppo_residual": ppo["residual"],
            })
        done = [p for p in pairs if p["class_id"] == class_id]
        bc = sum(p["bc_success"] for p in done)
        pp = sum(p["ppo_success"] for p in done)
        print(f"  类别 {class_id}: BC-T {bc}/{len(done)}  PPO {pp}/{len(done)}", flush=True)
    env.close()

    n = len(pairs)
    bc_ok = sum(p["bc_success"] for p in pairs)
    ppo_ok = sum(p["ppo_success"] for p in pairs)

    # 配对计数
    ppo_only = [p for p in pairs if p["ppo_success"] and not p["bc_success"]]  # PPO 赢
    bc_only = [p for p in pairs if p["bc_success"] and not p["ppo_success"]]   # BC 赢
    both = sum(1 for p in pairs if p["bc_success"] and p["ppo_success"])
    neither = sum(1 for p in pairs if not p["bc_success"] and not p["ppo_success"])
    p_value = mcnemar(len(ppo_only), len(bc_only))

    print(f"\n{'='*76}")
    print(f"配对对比（{n} 个 (类别,种子) 组合，同场景分别跑 BC-T 与残差 PPO）")
    print(f"{'='*76}")
    print(f"  BC-T 成功        {bc_ok}/{n} ({bc_ok/n:.0%})")
    print(f"  残差 PPO 成功    {ppo_ok}/{n} ({ppo_ok/n:.0%})")
    print(f"{'-'*76}")
    print(f"  两者都成功       {both}")
    print(f"  两者都失败       {neither}")
    print(f"  PPO 赢（BC 失败→PPO 成功） {len(ppo_only)}")
    print(f"  BC 赢（BC 成功→PPO 失败） {len(bc_only)}")
    print(f"  McNemar 精确检验 p = {p_value:.4f}", flush=True)

    print(f"\n{'='*76}")
    if p_value < 0.05 and len(ppo_only) > len(bc_only):
        print("  ✓ 残差 PPO 显著优于 BC-T（p<0.05）")
        print(f"    这些场景值得录成视频作为证据")
    elif len(ppo_only) > len(bc_only) * 1.5 and len(ppo_only) >= 5:
        print(f"  ~ 趋势正向但不显著：PPO 赢 {len(ppo_only)} 次 vs BC 赢 {len(bc_only)} 次")
        print("    可以录这些场景，但需说明样本量不足")
    elif len(ppo_only) == 0:
        print("  ✗ 没有任何场景是 PPO 赢的 —— 无法展示 PPO 变好")
    else:
        print(f"  ✗ 无证据支持 PPO 更优（PPO 赢 {len(ppo_only)}，BC 赢 {len(bc_only)}）")
    print(f"{'='*76}\n")

    # 列出 PPO 赢的具体场景
    if ppo_only:
        print("PPO 赢的场景（可作为录像候选）：")
        for p in ppo_only[:20]:
            print(f"  class={p['class_id']} seed={p['seed']}  "
                  f"BC推开={p['bc_push']*1000:.0f}mm → PPO推开={p['ppo_push']*1000:.0f}mm  "
                  f"残差={p['ppo_residual']:.3f}")
    if bc_only:
        print("\nBC 赢的场景（说明代价）：")
        for p in bc_only[:20]:
            print(f"  class={p['class_id']} seed={p['seed']}  "
                  f"BC推开={p['bc_push']*1000:.0f}mm → PPO推开={p['ppo_push']*1000:.0f}mm")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "checkpoint": str(ckpt), "n": n, "bc_success": bc_ok, "ppo_success": ppo_ok,
            "ppo_only": len(ppo_only), "bc_only": len(bc_only), "both": both,
            "neither": neither, "mcnemar_p": p_value, "pairs": pairs,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nsaved {args.output}", flush=True)


if __name__ == "__main__":
    main()
