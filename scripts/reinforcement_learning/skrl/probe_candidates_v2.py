"""同 seed / 同 layout / 同目标实体的偏航候选配对枚举（严格版）。

相对 probe_candidates.py 的修正：
  1. 每个 trial 记录完整指纹（9 件物体坐标、实体 idx、类别、object_slots、视觉坐标、
     闭合阶段命令腕位），五条 trial 必须指纹完全一致，否则该 layout 判 identity_fail 并记录；
  2. 0° 跑三次（base / repeat_a / repeat_b），顺序随 layout 打乱，
     用于同时估计「仿真噪声」和「执行顺序是否影响结果」；
  3. 输出 mixed / rescue / repeat_disagree / paired win-loss-tie，并对不一致对给精确二项 p；
  4. 指纹不一致的 layout 不进入统计，单独计数。
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from .residual_grasp_env import ResidualGraspEnv

TRIALS = (("base", 0), ("minus", -35), ("plus", 35), ("repeat_a", 0), ("repeat_b", 0))


def binom_two_sided(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def fingerprint(env) -> dict:
    """可配对性指纹：布局、目标实体、类别、槽位、视觉坐标、闭合命令位姿。"""
    close = [i for i, (p, _) in enumerate(env_schedule()) if p == 2][-1]
    return {
        "positions": [o.get_pos().cpu().numpy().tolist() for o in env.env.objects],
        "entity_id": int(env.entity.idx),
        "class_id": int(env.class_id),
        "object_slots": [int(v) for v in env.env.object_slots],
        "detection": [float(v) for v in env.detection.position_m],
        "origin": [float(v) for v in env.origin.cpu().numpy()],
        "close_wrist": [float(v) for v in env.base_wrist[close].cpu().numpy()],
        "yaw_deg": float(env.yaw_deg),
    }


def env_schedule():
    from scripts import train_sorting_act as act
    return act.SCHEDULE


def same_fingerprint(a: dict, b: dict) -> bool:
    if a["entity_id"] != b["entity_id"] or a["class_id"] != b["class_id"]:
        return False
    if a["object_slots"] != b["object_slots"]:
        return False
    for key in ("positions", "detection", "origin"):
        if not np.allclose(np.asarray(a[key], dtype=float), np.asarray(b[key], dtype=float),
                           rtol=0.0, atol=1e-6):
            return False
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layouts", type=int, default=100)
    p.add_argument("--base-seed", type=int, default=380000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    rows, bad = [], []
    try:
        with (args.output / "rows.jsonl").open("x", buffering=1) as log:
            for i in range(args.layouts):
                seed = args.base_seed + i
                order = list(TRIALS)
                random.Random(seed * 7919 + 13).shuffle(order)
                trials, prints = {}, {}
                for name, yaw in order:
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    env.episode_count = i % 3
                    env.yaw_deg = yaw
                    env.reset(seed=seed)
                    assert float(env.yaw_deg) == float(yaw), (seed, name, env.yaw_deg)
                    prints[name] = fingerprint(env)
                    zero = np.zeros(env.action_space.shape, dtype=np.float32)
                    ik_fail, physics = 0, None
                    try:
                        while True:
                            _, _, term, trunc, info = env.step(zero)
                            ik_fail += int(not info["ik_ok"])
                            if bool(term) or bool(trunc):
                                break
                    except Exception as exc:  # Genesis 约束力 NaN 等硬失败：记一条，不中断整批
                        physics = f"{type(exc).__name__}: {exc}".split("\n")[0][:160]
                        info = {"success": False, "max_push_m": 0.0, "finger_travel": 0.0}
                    trials[name] = {
                        "success": bool(info["success"]) and physics is None,
                        "physics_error": physics,
                        "steps": int(env.step_idx),
                        "max_push_m": float(info["max_push_m"]),
                        "ik_failures": int(ik_fail),
                        "finger_travel": float(info["finger_travel"]),
                    }
                ref = prints["base"]
                ok = all(same_fingerprint(ref, prints[name]) for name, _ in TRIALS)
                row = {
                    "seed": seed, "class_id": int(ref["class_id"]),
                    "entity_id": int(ref["entity_id"]),
                    "positions": ref["positions"],
                    "object_slots": ref["object_slots"],
                    "detection": ref["detection"],
                    "close_wrist": {name: prints[name]["close_wrist"] for name, _ in TRIALS},
                    "identity_ok": bool(ok),
                    **{name: trials[name] for name, _ in TRIALS},
                }
                print(json.dumps(row, allow_nan=False), file=log)
                (rows if ok else bad).append(row)
                left = args.layouts - i - 1
                if (i + 1) % 10 == 0 or not left:
                    print(f"[{args.base_seed}] {i + 1}/{args.layouts} ok={len(rows)} bad={len(bad)}",
                          flush=True)
    finally:
        env.close()

    zeros = ("base", "repeat_a", "repeat_b")
    zero_pass = [r for r in rows if any(r[n]["success"] for n in zeros)]
    zero_fail = [r for r in rows if not any(r[n]["success"] for n in zeros)]

    def paired(name: str) -> dict:
        ref = [any(r[n]["success"] for n in zeros) for r in rows]
        cur = [r[name]["success"] for r in rows]
        wins = sum(c and not b for b, c in zip(ref, cur))
        losses = sum(b and not c for b, c in zip(ref, cur))
        return {"vs_zero_majority": {"win": wins, "loss": losses, "tie": len(rows) - wins - losses,
                                     "p_two_sided": round(binom_two_sided(wins, losses), 5)},
                "vs_base_only": {"win": sum((not r["base"]["success"]) and r[name]["success"] for r in rows),
                                 "loss": sum(r["base"]["success"] and (not r[name]["success"]) for r in rows),
                                 "tie": sum(r["base"]["success"] == r[name]["success"] for r in rows)}}

    stats = {
        "layouts_total": len(rows) + len(bad),
        "layouts_identity_ok": len(rows),
        "layouts_identity_fail": len(bad),
        "pass": {name: sum(r[name]["success"] for r in rows) for name, _ in TRIALS},
        "all_zero_pass": len(zero_pass),
        "all_zero_fail": len(zero_fail),
        "zero_noise": {f"{a}_vs_{b}": sum(r[a]["success"] != r[b]["success"] for r in rows)
                       for a, b in (("base", "repeat_a"), ("base", "repeat_b"),
                                    ("repeat_a", "repeat_b"))},
        "mixed": sum(len({r["base"]["success"], r["minus"]["success"], r["plus"]["success"]}) > 1
                     for r in rows),
        "all_pass": sum(r["base"]["success"] and r["minus"]["success"] and r["plus"]["success"]
                        for r in rows),
        "all_fail": sum(not (r["base"]["success"] or r["minus"]["success"] or r["plus"]["success"])
                        for r in rows),
        "rescue": sum((not any(r[n]["success"] for n in zeros))
                      and (r["minus"]["success"] or r["plus"]["success"]) for r in rows),
        "rescue_minus": sum((not any(r[n]["success"] for n in zeros)) and r["minus"]["success"]
                            for r in rows),
        "rescue_plus": sum((not any(r[n]["success"] for n in zeros)) and r["plus"]["success"]
                           for r in rows),
        "any_candidate_rescues_zero_fail": sum(
            r["minus"]["success"] or r["plus"]["success"] for r in zero_fail),
        "paired": {name: paired(name) for name in ("minus", "plus")},
        "by_class": {},
        "mean_push_m": {name: float(np.mean([r[name]["max_push_m"] for r in rows]))
                        for name, _ in TRIALS},
    }
    for cls in range(3):
        sub = [r for r in rows if r["class_id"] == cls]
        stats["by_class"][cls] = {
            "n": len(sub),
            **{name: sum(r[name]["success"] for r in sub) for name, _ in TRIALS},
        }
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    (args.output / "summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
