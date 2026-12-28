"""HandV1 诊断：修复 IK 之后，失败回合究竟失败在哪。

HandV0 的失败主要是 IK 连锁崩溃。启用 robust IK 后 IK 失败大幅下降，
但成功率没变 —— 说明还有别的失败机制。这里逐阶段追踪。
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import torch

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def run(episodes: int, base_seed: int, robust: bool) -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=robust)
    rows = []
    try:
        for index in range(episodes):
            env._forced_seed = base_seed + index
            env.reset()
            home = env.home.cpu().numpy()
            origin = env.origin.cpu().numpy()

            lifts, contacts, phases, tcp_z, ik_flags = [], [], [], [], []
            done, info, step = False, {}, 0
            while not done:
                phase = act.SCHEDULE[min(step, len(act.SCHEDULE) - 1)][0]
                _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
                lifts.append(float(info["lift_m"]))
                contacts.append(int(info["contacts"]))
                phases.append(phase)
                tcp = env._last_obs["state"]["gripper"]["tcp_pos"].flatten().cpu().numpy()
                tcp_z.append(float(tcp[2]))
                ik_flags.append(bool(info.get("ik_ok", True)))
                done = bool(term) or bool(trunc)
                step += 1

            lifts = np.asarray(lifts)
            contacts = np.asarray(contacts)
            phases = np.asarray(phases)
            tcp_z = np.asarray(tcp_z)

            # 每个阶段的最低抬升与最大抬升
            per_phase = {}
            for p in range(5):
                mask = phases == p
                if mask.any():
                    per_phase[p] = (float(lifts[mask].max()), float(lifts[mask].min()))

            rows.append({
                "success": bool(info.get("success")),
                "class_id": int(info.get("class_id", -1)),
                "peak": float(lifts.max()) if len(lifts) else 0.0,
                "any_opposed": bool(any((c & 1) and (c & 14) for c in contacts)),
                # 闭合阶段（phase 2）结束时物体是否已被抓住（抬升 > 3mm）
                "grasped_at_close": bool(phases.size and (lifts[phases == 2].max() > 0.003) if (phases == 2).any() else False),
                # 接近阶段（phase 0）结束时 TCP 是否已到物体附近
                "tcp_z_at_phase1": float(tcp_z[phases == 1][0]) if (phases == 1).any() else -1.0,
                "origin_z": float(origin[2]),
                "home_z": float(home[2]),
                "per_phase": per_phase,
                "ik_fail_steps": sum(1 for f in ik_flags if not f),
                "steps": step,
            })
    finally:
        env.close()

    n = len(rows)
    ok = [r for r in rows if r["success"]]
    bad = [r for r in rows if not r["success"]]
    print(f"\n{'='*74}")
    print(f"robust_ik={robust}  总 {n}  成功 {len(ok)} ({len(ok)/n:.0%})  失败 {len(bad)}")
    print(f"{'='*74}")
    for label, subset in (("成功", ok), ("失败", bad)):
        if not subset:
            continue
        grasped = sum(r["grasped_at_close"] for r in subset)
        opposed = sum(r["any_opposed"] for r in subset)
        ikf = np.mean([r["ik_fail_steps"] for r in subset])
        print(f"\n{label} ({len(subset)})：闭合末已抓住 {grasped}/{len(subset)}  "
              f"任一对指接触 {opposed}/{len(subset)}  IK失败步均值 {ikf:.1f}")
        for p in range(5):
            vals = [r["per_phase"][p][0] for r in subset if p in r["per_phase"]]
            if vals:
                print(f"    阶段{p} 最大抬升均值 {np.mean(vals):.4f}m")
    print(f"{'='*74}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--robust", action="store_true", default=True)
    parser.add_argument("--single", dest="robust", action="store_false")
    args = parser.parse_args()
    run(args.episodes, args.base_seed, args.robust)


if __name__ == "__main__":
    main()
