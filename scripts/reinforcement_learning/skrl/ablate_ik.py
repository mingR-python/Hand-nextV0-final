"""消融：逐项验证 HandV1 修复对零残差成功率的影响。

所有配置跑同一批种子，零残差（纯 BC-T 轨迹），只改环境开关。
这样任何提升都只能来自修复本身，与 PPO 无关。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

# (名称, use_robust_ik, frame_stack)
CONFIGS = {
    "handv0 (single IK, 1 frame)": (False, 1),
    "robust IK": (True, 1),
    "robust IK + 4-frame": (True, 4),
}


def evaluate(use_robust_ik: bool, frame_stack: int, episodes: int, base_seed: int) -> dict:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           use_robust_ik=use_robust_ik, frame_stack=frame_stack)
    rows = []
    try:
        for index in range(episodes):
            env._forced_seed = base_seed + index
            env.reset()
            env.ik_calls = env.ik_failures = 0
            done, info, steps = False, {}, 0
            while not done:
                _obs, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
                done = bool(term) or bool(trunc)
                steps += 1
            rows.append({
                "success": bool(info.get("success")),
                "class_id": int(info.get("class_id", -1)),
                "lift": float(info.get("lift_m", 0.0)),
                "steps": steps,
                "ik_calls": env.ik_calls,
                "ik_failures": env.ik_failures,
            })
    finally:
        env.close()
    return {"rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    print(f"\n{'='*76}")
    print(f"IK / 观测修复消融（零残差，{args.episodes} 回合 / 组，种子 {args.base_seed}+）")
    print(f"{'='*76}")
    print(f"{'配置':<30} {'成功率':>12} {'IK失败步':>12} {'峰值抬升':>12}")
    print(f"{'-'*76}")

    report = {}
    for name, (robust, stack) in CONFIGS.items():
        out = evaluate(robust, stack, args.episodes, args.base_seed)
        rows = out["rows"]
        n = len(rows)
        ok = sum(r["success"] for r in rows)
        ik_fail = sum(r["ik_failures"] for r in rows)
        ik_call = sum(r["ik_calls"] for r in rows)
        lift = np.mean([r["lift"] for r in rows])
        print(f"{name:<30} {ok:>4}/{n:<3} {ok/n:>5.0%} "
              f"{ik_fail:>5}/{ik_call:<6} {lift:>10.3f}m", flush=True)
        by_class = {}
        for row in rows:
            by_class.setdefault(row["class_id"], []).append(row["success"])
        detail = "  ".join(f"形状{c}:{sum(v)}/{len(v)}" for c, v in sorted(by_class.items()))
        print(f"{'':<30} {detail}", flush=True)
        report[name] = {"success": ok, "n": n, "ik_failures": ik_fail,
                        "ik_calls": ik_call, "rows": rows}

    print(f"{'='*76}\n")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
