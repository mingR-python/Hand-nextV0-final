"""诊断残差抓取环境的失败模式：视觉误差、抬升轨迹、接触时序。

跑零残差（纯 BC-T）若干回合，记录每个失败回合的关键指标，
用来决定 PPO 该优化什么，而不是盲调超参。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv, flat_state


def run_diagnosis(episodes: int, base_seed: int, output: Path | None) -> dict:
    """跑零残差回合，收集失败模式指标。"""
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    rows = []

    for index in range(episodes):
        env._forced_seed = base_seed + index
        obs, _ = env.reset()

        # 视觉估计位置 vs 真实物体位置：抓空的首要嫌疑
        visual = np.asarray(env.detection.position_m, dtype=float)
        truth = env.entity.get_pos().cpu().numpy()
        visual_error = float(np.linalg.norm(visual[:2] - truth[:2]))

        lifts, contacts_hist = [], []
        done = False
        info = {}
        step = 0
        while not done:
            obs, reward, terminated, truncated, info = env.step(np.zeros(22, dtype=np.float32))
            lifts.append(float(info["lift_m"]))
            contacts_hist.append(int(info["contacts"]))
            done = bool(terminated) or bool(truncated)
            step += 1

        lifts = np.asarray(lifts)
        # 何时第一次接触（拇指 + 对向指）
        first_contact = next(
            (i for i, c in enumerate(contacts_hist) if (c & 1) and (c & 14)),
            None,
        )
        rows.append({
            "episode": index,
            "seed": base_seed + index,
            "success": bool(info.get("success", False)),
            "class_id": int(info.get("class_id", -1)),
            "peak_lift": float(lifts.max()) if len(lifts) else 0.0,
            "final_lift": float(lifts[-1]) if len(lifts) else 0.0,
            "steps": step,
            "visual_error_m": visual_error,
            "first_contact_step": first_contact,
            "any_contact": any(c != 0 for c in contacts_hist),
            "opposed_contact": first_contact is not None,
            "dropped": bool(lifts.max() >= 0.05 and lifts[-1] < 0.02),
        })

    env.close()
    return {"rows": rows}


def summarize(report: dict) -> None:
    rows = report["rows"]
    n = len(rows)
    ok = [r for r in rows if r["success"]]
    bad = [r for r in rows if not r["success"]]

    print(f"\n{'='*70}")
    print(f"总回合 {n}  成功 {len(ok)} ({len(ok)/n:.0%})  失败 {len(bad)}")
    print(f"{'='*70}")

    def stat(label, values, fmt="{:.4f}"):
        if not values:
            print(f"  {label:<26} (无样本)")
            return
        arr = np.asarray(values, dtype=float)
        print(f"  {label:<26} mean={fmt.format(arr.mean())} "
              f"std={fmt.format(arr.std())} min={fmt.format(arr.min())} max={fmt.format(arr.max())}")

    print("\n--- 视觉误差（估计位置 vs 真实位置，水平）---")
    stat("全部", [r["visual_error_m"] for r in rows])
    stat("成功回合", [r["visual_error_m"] for r in ok])
    stat("失败回合", [r["visual_error_m"] for r in bad])

    print("\n--- 峰值抬升 ---")
    stat("全部", [r["peak_lift"] for r in rows])
    stat("成功回合", [r["peak_lift"] for r in ok])
    stat("失败回合", [r["peak_lift"] for r in bad])

    print("\n--- 失败模式分类 ---")
    buckets = defaultdict(list)
    for r in bad:
        if not r["any_contact"]:
            buckets["完全没接触（抓空）"].append(r)
        elif not r["opposed_contact"]:
            buckets["只有单侧接触（夹偏）"].append(r)
        elif r["peak_lift"] < 0.05:
            buckets["接触但没抬起（夹持力不足/滑）"].append(r)
        elif r["dropped"]:
            buckets["抬起后掉落"].append(r)
        else:
            buckets["其他"].append(r)
    for name, group in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        pct = len(group) / max(len(bad), 1)
        errs = [r["visual_error_m"] for r in group]
        print(f"  {name:<30} {len(group):>3}  占失败 {pct:>5.1%}  "
              f"视觉误差均值 {np.mean(errs):.4f}m" if errs else name)

    print("\n--- 按形状 ---")
    for class_id in sorted({r["class_id"] for r in rows}):
        group = [r for r in rows if r["class_id"] == class_id]
        succ = sum(r["success"] for r in group)
        print(f"  形状 {class_id}: {succ}/{len(group)} ({succ/len(group):.0%})")

    print(f"\n{'='*70}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=None, help="可选：保存原始行到 JSON")
    args = parser.parse_args()

    report = run_diagnosis(args.episodes, args.base_seed, args.output)
    summarize(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
