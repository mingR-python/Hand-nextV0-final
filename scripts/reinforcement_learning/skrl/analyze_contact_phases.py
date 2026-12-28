"""分阶段碰撞/推动分析：接近 → 下降 → 闭合 → 抬升 → 搬运。

口径（避免重复历史错误）：
  · 跟踪误差一律用 eef_pos（FrankaArm.end_link FK 位置）对命令腕位；
    命令腕位由 act.solve 求的是同一个 end_link 位姿，两者同坐标系。
    tcp_pos 相对 eef_pos 有约 118mm 固定结构偏移，**不参与**跟踪误差；
    tcp 只在「手指接触几何」意义上单独记录，绝不与 eef 混比。
  · 接触前 = 目标物体尚未与手部建立对指接触（opposed=False）。
    推开惩罚只允许作用在这个区间；抓稳之后的搬运位移不算「推开」。
  · 邻居碰撞：统计目标以外任何物体在每阶段结束时的最大水平位移。
  · IK 失败按阶段统计。Genesis 物理 NaN 用 try/except 记为该回合物理失败。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .residual_grasp_env import ResidualGraspEnv

PHASE_NAMES = ("接近", "下降", "闭合", "抬升", "保持")


def schedule():
    from scripts import train_sorting_act as act
    return act.SCHEDULE


def phase_of(step_idx: int) -> str:
    sch = schedule()
    return PHASE_NAMES[sch[min(step_idx, len(sch) - 1)][0]]


def run_one(env, seed: int, class_id: int, yaw: float) -> dict:
    env.episode_count = class_id
    env.yaw_deg = yaw
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env.reset(seed=seed)

    target_idx = int(env.entity.idx)
    start = {o.idx: o.get_pos().cpu().numpy().copy() for o in env.env.objects}
    per_phase = defaultdict(lambda: {
        "steps": 0, "push_target_m": 0.0, "ik_fail": 0, "track_err_m": [],
        "prev_contact_drift_m": 0.0, "opposed_steps": 0, "neighbour_disp_m": 0.0,
    })
    # 邻居位移要按阶段「本阶段增量」统计，否则会沿阶段累加，无法归因。
    phase_start_neighbour = {}
    prev_pos = start[target_idx][:2].copy()
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    step, info, physics_nan = 0, {}, None
    max_drift_before_contact = 0.0
    try:
        while True:
            phase = phase_of(step)
            idx = min(step, len(schedule()) - 1)
            cmd = env.base_wrist[idx].cpu().numpy()
            _obs, _r, term, trunc, info = env.step(zero)
            eef = env._last_obs["state"]["manipulator"]["eef_pos"].flatten().cpu().numpy()
            rec = per_phase[phase]
            rec["steps"] += 1
            rec["track_err_m"].append(float(np.linalg.norm(eef - cmd)))
            rec["ik_fail"] += int(not info["ik_ok"])
            contacts = int(info["contacts"])
            opposed = bool(contacts & 1 and contacts & (2 | 4 | 8))
            rec["opposed_steps"] += int(opposed)
            tgt = env.entity.get_pos().cpu().numpy()
            drift = float(np.linalg.norm(tgt[:2] - prev_pos))
            if not opposed:
                max_drift_before_contact = max(max_drift_before_contact, drift)
                rec["prev_contact_drift_m"] += drift
            rec["push_target_m"] += drift  # 本阶段物体步位移累加（逐阶段归因）
            prev_pos = tgt[:2].copy()
            # 邻居：记录本阶段内任一非目标物体相对阶段起点的最大位移（保证非负、可归因）
            phase_start_neighbour.setdefault(phase, {i: o.get_pos().cpu().numpy().copy()
                                                     for i, o in ((o.idx, o) for o in env.env.objects)})
            for o in env.env.objects:
                if o.idx == target_idx:
                    continue
                base = phase_start_neighbour[phase][o.idx]
                rec["neighbour_disp_m"] = max(
                    rec["neighbour_disp_m"],
                    float(np.linalg.norm(o.get_pos().cpu().numpy()[:2] - base[:2])))
            step += 1
            if bool(term) or bool(trunc):
                break
    except Exception as exc:  # Genesis 物理 NaN 之类的硬失败
        physics_nan = f"{type(exc).__name__}: {exc}".split("\n")[0][:160]

    final = {o.idx: o.get_pos().cpu().numpy().copy() for o in env.env.objects}
    return {
        "seed": seed, "class_id": int(env.class_id), "yaw": float(yaw),
        "entity_id": target_idx, "success": bool(info.get("success", False)) and not physics_nan,
        "physics_error": physics_nan, "steps": step,
        "max_push_target_mm": float(info.get("max_push_m", 0.0)) * 1000,
        "max_drift_before_contact_mm": max_drift_before_contact * 1000,
        "final_push_target_mm": float(np.linalg.norm(
            final[target_idx][:2] - start[target_idx][:2])) * 1000,
        "final_push_other_max_mm": float(max(
            [np.linalg.norm(final[i][:2] - start[i][:2]) for i in start if i != target_idx]
            or [0.0])) * 1000,
        "phases": {k: {
            "steps": v["steps"],
            "push_target_mm": v["push_target_m"] * 1000,
            "ik_fail": v["ik_fail"],
            "track_err_mm_mean": float(np.mean(v["track_err_m"])) * 1000 if v["track_err_m"] else 0.0,
            "track_err_mm_max": float(np.max(v["track_err_m"])) * 1000 if v["track_err_m"] else 0.0,
            "drift_before_contact_mm": v["prev_contact_drift_m"] * 1000,
            "neighbour_disp_mm": v["neighbour_disp_m"] * 1000,
            "opposed_rate": v["opposed_steps"] / max(1, v["steps"]),
        } for k, v in per_phase.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layouts", type=int, default=60)
    p.add_argument("--base-seed", type=int, default=380000)
    p.add_argument("--yaws", type=float, nargs="+", default=[0.0])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    rows = []
    try:
        with (args.output / "rows.jsonl").open("x", buffering=1) as log:
            for i in range(args.layouts):
                for yaw in args.yaws:
                    row = run_one(env, args.base_seed + i, i % 3, yaw)
                    print(json.dumps(row, allow_nan=False), file=log)
                    rows.append(row)
                if (i + 1) % 10 == 0 or i + 1 == args.layouts:
                    print(f"{i + 1}/{args.layouts}", flush=True)
    finally:
        env.close()

    def agg(subset):
        res = {}
        for phase in PHASE_NAMES:
            vals = [r["phases"][phase] for r in subset if phase in r["phases"]]
            if not vals:
                continue
            res[phase] = {
                "n": len(vals),
                "push_target_mm_mean": float(np.mean([v["push_target_mm"] for v in vals])),
                "push_target_mm_p90": float(np.percentile([v["push_target_mm"] for v in vals], 90)),
                "drift_before_contact_mm_mean": float(np.mean([v["drift_before_contact_mm"] for v in vals])),
                "neighbour_disp_mm_mean": float(np.mean([v["neighbour_disp_mm"] for v in vals])),
                "neighbour_disp_mm_p90": float(np.percentile([v["neighbour_disp_mm"] for v in vals], 90)),
                "ik_fail_rate": float(np.mean([v["ik_fail"] for v in vals])),
                "track_err_mm_mean": float(np.mean([v["track_err_mm_mean"] for v in vals])),
                "track_err_mm_p90": float(np.percentile([v["track_err_mm_max"] for v in vals], 90)),
                "opposed_rate": float(np.mean([v["opposed_rate"] for v in vals])),
            }
        return res

    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]
    summary = {
        "n": len(rows), "success": len(succ), "fail": len(fail),
        "physics_errors": sum(1 for r in rows if r["physics_error"]),
        "by_yaw": {str(y): {"n": sum(1 for r in rows if r["yaw"] == y),
                            "success": sum(1 for r in rows if r["yaw"] == y and r["success"])}
                   for y in args.yaws},
        "phases_success": agg(succ),
        "phases_fail": agg(fail),
        "final_push_target_mm": {
            "success_mean": float(np.mean([r["final_push_target_mm"] for r in succ])) if succ else None,
            "fail_mean": float(np.mean([r["final_push_target_mm"] for r in fail])) if fail else None,
        },
        "neighbour_push_mm": {
            "success_mean": float(np.mean([r["final_push_other_max_mm"] for r in succ])) if succ else None,
            "fail_mean": float(np.mean([r["final_push_other_max_mm"] for r in fail])) if fail else None,
            "over_10mm_frac": float(np.mean([r["final_push_other_max_mm"] > 10.0 for r in rows])),
        },
        "max_drift_before_contact_mm": {
            "success_mean": float(np.mean([r["max_drift_before_contact_mm"] for r in succ])) if succ else None,
            "fail_mean": float(np.mean([r["max_drift_before_contact_mm"] for r in fail])) if fail else None,
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
