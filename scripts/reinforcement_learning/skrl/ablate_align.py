"""验证闭环重测修复：接近阶段把物体推走后能否救回。

同一批种子，零残差（纯 BC-T 轨迹），只改是否启用闭环检查：

  baseline  原始开环轨迹（HandV0 行为）
  closed    闭合前视觉重测；漂移超阈值则重建剩余轨迹
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl import grasp_align
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

# 闭合阶段起始步（PHASE_STEPS[0] + PHASE_STEPS[1]）
CLOSE_START = act.PHASE_STEPS[0] + act.PHASE_STEPS[1]


def evaluate(use_closed_loop: bool, episodes: int, base_seed: int) -> dict:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=True)
    rows = []
    try:
        for index in range(episodes):
            env._forced_seed = base_seed + index
            env.reset()
            object_start = env.entity.get_pos().cpu().numpy().copy()
            done, info, step = False, {}, 0
            check = None

            while not done:
                # 闭合阶段第一步之前做闭环检查
                if use_closed_loop and check is None and env.step_idx >= CLOSE_START:
                    check = grasp_align.close_loop_check(env, env.camera)
                _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
                done = bool(term) or bool(trunc)
                step += 1

            drifted = check.get("drift_m", -1.0) if check else -1.0
            rows.append({
                "success": bool(info.get("success")),
                "class_id": int(info.get("class_id", -1)),
                "drift_m": drifted,
                "measured": bool(check.get("measured")) if check else False,
                "action": check.get("action", "none") if check else "none",
                "rebuilt": bool(check.get("rebuilt")) if check else False,
                "object_shift": float(np.linalg.norm(
                    env.entity.get_pos().cpu().numpy()[:2] - object_start[:2])),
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

    print(f"\n{'='*80}")
    print(f"闭环重测消融（零残差，{args.episodes} 回合 / 组，种子 {args.base_seed}+）")
    print(f"{'='*80}")
    print(f"{'配置':<22} {'成功率':>11} {'测到':>7} {'需重建':>8} {'漂移均值':>11}")
    print(f"{'-'*80}")

    report = {}
    for name, enabled in (("baseline (开环)", False), ("closed-loop", True)):
        out = evaluate(enabled, args.episodes, args.base_seed)
        rows = out["rows"]
        n = len(rows)
        ok = sum(r["success"] for r in rows)
        if enabled:
            measured = sum(r["measured"] for r in rows)
            rebuilt = sum(r["rebuilt"] for r in rows)
            drifts = [r["drift_m"] for r in rows if r["drift_m"] >= 0]
            drift_txt = f"{np.mean(drifts)*1000:.1f}mm" if drifts else "-"
            print(f"{name:<22} {ok:>4}/{n:<3}{ok/n:>5.0%} {measured:>7} {rebuilt:>8} {drift_txt:>11}", flush=True)
        else:
            print(f"{name:<22} {ok:>4}/{n:<3}{ok/n:>5.0%} {'-':>7} {'-':>8} {'-':>11}", flush=True)

        by_class = {}
        for row in rows:
            by_class.setdefault(row["class_id"], []).append(row["success"])
        detail = "  ".join(f"形状{c}:{sum(v)}/{len(v)}" for c, v in sorted(by_class.items()))
        print(f"{'':<22} {detail}", flush=True)
        report[name] = {"success": ok, "n": n, "rows": rows}

    print(f"{'='*80}\n")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
