"""验证：改变接近路径形状，能否救回「近基座物体」的抓取。

═══════════════════════════════════════════════════════════════
已诊断的失败模式
═══════════════════════════════════════════════════════════════

`diagnose_collision.py`，120 次抓取实测：

| 到基座距离 | 样本 | 成功率 |
|---|---|---|
| 0.20–0.28m | 11 | **9%** |
| 0.28–0.34m | 16 | **12%** |
| 0.34–0.40m | 39 | 87% |
| 0.40–0.46m | 38 | 100% |
| 0.46–0.60m | 16 | 100% |

相关系数 +0.705（强相关）。**不是碰撞**——目标周围 8cm 内邻居数恒为 0。

═══ 假设：接近路径形状不对 ═══

`train_sorting_act.blend_origin`：
    home.lerp(origin, smooth(progress))       # 阶段0：从 home 直线插值到物体

对近基座物体，这条直线几乎垂直往下 —— 手像「垂直砸下去」，
腕部姿态接近奇异，IK 解出的构型抓不住。

修复假设：改成「先水平移到物体正上方，再垂直下降」的两段式路径。

═══════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl import grasp_fixes as fix
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def blend_origin_two_stage(home, origin, phase, progress, *, hover=0.10):
    """两段式接近：先水平到物体上方（保持高度），再垂直下降。

    阶段 0 的前半段：水平移动，z 保持 home 高度
    阶段 0 的后半段：垂直下降，xy 固定在物体上方
    """
    if phase != 0:
        return origin
    s = act.smooth(progress)
    if s < 0.5:
        # 前半：水平插值，高度不变
        t = s / 0.5
        out = home.clone()
        out[:2] = home[:2].lerp(origin[:2], t)
        return out
    # 后半：垂直下降
    t = (s - 0.5) / 0.5
    out = origin.clone()
    out[2] = home[2] + (origin[2] - home[2]) * t
    return out


def run_episode(env, seed: int, class_id: int, two_stage: bool, hover: float) -> dict:
    env.episode_count = class_id
    env._forced_seed = seed
    env.reset()

    base_dist = float(np.linalg.norm(np.asarray(env.detection.position_m)[:2]))
    prediction = env.predictions[class_id]

    # 重建 base_wrist
    for index, ((phase, progress), row) in enumerate(zip(act.SCHEDULE, prediction, strict=True)):
        if two_stage:
            base = blend_origin_two_stage(env.home, env.origin, phase, progress, hover=hover)
        else:
            base = act.blend_origin(env.home, env.origin, phase, progress)
        env.base_wrist[index] = row[:3] + base
        env.base_fingers[index] = row[3:]

    done, info, ik_fail = False, {}, 0
    orig_solve = act.solve
    stats = {"calls": 0, "fails": 0}

    def counting(arm, link, quat, qpos, pos):
        stats["calls"] += 1
        r = orig_solve(arm, link, quat, qpos, pos)
        if r is None:
            stats["fails"] += 1
        return r

    act.solve = counting
    try:
        while not done:
            _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
            done = bool(term) or bool(trunc)
    finally:
        act.solve = orig_solve

    return {
        "success": bool(info.get("success")),
        "push": float(info.get("max_push_m", 0.0)),
        "base_dist": base_dist,
        "ik_fail": stats["fails"],
        "ik_calls": stats["calls"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=180000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)

    print(f"\n{'='*80}")
    print(f"接近路径形状对比（{args.scenes} 场景 × 3 类）")
    print(f"{'='*80}")

    report = {}
    try:
        for label, two_stage, hover in (
            ("原路径(直线下探)", False, 0.10),
            ("两段式(hover=0.08)", True, 0.08),
            ("两段式(hover=0.12)", True, 0.12),
        ):
            rows = []
            for i in range(args.scenes):
                seed = args.base_seed + i
                for class_id in range(3):
                    rows.append(run_episode(env, seed, class_id, two_stage, hover))
            n = len(rows)
            ok = sum(r["success"] for r in rows)
            near = [r for r in rows if r["base_dist"] < 0.34]
            far = [r for r in rows if r["base_dist"] >= 0.34]
            near_ok = sum(r["success"] for r in near)
            far_ok = sum(r["success"] for r in far)
            ik_fails = sum(r["ik_fail"] for r in rows)
            report[label] = {
                "n": n, "success": ok, "rate": ok / n,
                "near_n": len(near), "near_ok": near_ok,
                "near_rate": near_ok / len(near) if near else 0.0,
                "far_n": len(far), "far_ok": far_ok,
                "far_rate": far_ok / len(far) if far else 0.0,
                "ik_fails": ik_fails,
            }
            print(f"\n{label}")
            print(f"  全部      {ok:>3}/{n:<3} {ok/n:>5.0%}")
            print(f"  近基座    {near_ok:>3}/{len(near):<3} {report[label]['near_rate']:>5.0%}"
                  f"   (<0.34m)")
            print(f"  远基座    {far_ok:>3}/{len(far):<3} {report[label]['far_rate']:>5.0%}"
                  f"   (>=0.34m)")
            print(f"  IK 失败   {ik_fails:>3} 次", flush=True)
    finally:
        env.close()

    print(f"\n{'='*80}")
    print("判定：")
    base = report["原路径(直线下探)"]
    best = max(report.items(), key=lambda kv: kv[1]["near_rate"])
    print(f"  原路径 近基座成功率      {base['near_rate']:.0%}")
    print(f"  最佳  {best[0]}  {best[1]['near_rate']:.0%}")
    gain = best[1]["near_rate"] - base["near_rate"]
    if gain > 0.15:
        print(f"  ✓ 改接近路径形状可提升近基座成功率 {gain:+.0%}")
        print(f"    → 这是规则层面就能修的，不需要 RL")
    elif gain > 0.05:
        print(f"  ~ 有小幅提升（{gain:+.0%}），但不够决定性")
    else:
        print(f"  ✗ 改路径形状没有明显帮助 —— 近基座问题另有原因")
    print(f"{'='*80}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
