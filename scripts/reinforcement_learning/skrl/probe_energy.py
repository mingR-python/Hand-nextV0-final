"""能耗优化的可行性分析：哪些动作是必需的，哪些可以省？

═══════════════════════════════════════════════════════════════
为什么加性残差做不到省能
═══════════════════════════════════════════════════════════════

残差形式是 `动作 = BC-T动作 + delta`。delta 加多少都只会让动作变大。
要省能，必须**直接修改 BC-T 的动作序列本身**（缩放、平滑、裁剪），
这不是 RL 的连续微调能做的。

═══════════════════════════════════════════════════════════════
本脚本测什么
═══════════════════════════════════════════════════════════════

把 BC-T 的动作序列按不同方式「压缩」，测成功率和耗能：

  baseline      当前 BC-T 原始动作
  scaled_0.9    动作幅度 × 0.9（腕部行程少 10%）
  scaled_0.8    × 0.8
  scaled_0.7    × 0.7
  finger_scaled 只压缩手指动作，不压腕部
  smooth_2x     动作序列做二阶平滑（去掉高频抖动）

若某些压缩仍能保持成功率，那就有真实的省能空间，
且这是「修改动作序列」而非「叠加残差」，能真正降低耗能。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv
from scripts.sorting_pick_place import CHECKPOINT, load_predictions


def smooth_sequence(seq: torch.Tensor, window: int = 5) -> torch.Tensor:
    """对动作序列做移动平均平滑，去掉高频抖动。"""
    if window <= 1:
        return seq
    kernel = torch.ones(window, device=seq.device) / window
    out = seq.clone()
    n = seq.shape[0]
    for t in range(n):
        lo = max(0, t - window // 2)
        hi = min(n, lo + window)
        lo = max(0, hi - window)
        out[t] = seq[lo:hi].mean(dim=0)
    return out


def run_with_seq(env, seq: torch.Tensor, class_id: int, seed: int) -> dict:
    """用给定动作序列跑一回合。

    seq 必须是**已经过 smooth_prediction** 的最终序列（与生产一致）。
    """
    env.episode_count = class_id
    env._forced_seed = seed
    env.reset()

    seq = seq.to(env.device)
    origin, home = env.origin, env.home
    for index in range(env.max_steps):
        phase, progress = act.SCHEDULE[index]
        base = act.blend_origin(home, origin, phase, progress)
        env.base_wrist[index] = seq[index, :3] + base
        env.base_fingers[index] = seq[index, 3:]

    done, info = False, {}
    wrist_path = 0.0
    prev = None
    while not done:
        _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
        tcp = env._last_obs["state"]["gripper"]["tcp_pos"].flatten().cpu().numpy()
        if prev is not None:
            wrist_path += float(np.linalg.norm(tcp - prev))
        prev = tcp
        done = bool(term) or bool(trunc)
    return {
        "success": bool(info.get("success")),
        "push": float(info.get("max_push_m", 0.0)),
        "finger": float(info.get("finger_travel", 0.0)),
        "wrist_path": wrist_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=45)
    parser.add_argument("--base-seed", type=int, default=140000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cpu")
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)
    predictions = load_predictions(CHECKPOINT, env.device)  # 与生产完全相同的预测

    # 预处理各种压缩版本
    variants = {}
    variants["baseline"] = {c: predictions[c] for c in range(len(act.CLASSES))}
    for s in (0.9, 0.8, 0.7):
        variants[f"scaled_{s}"] = {c: predictions[c] * s for c in range(len(act.CLASSES))}
    variants["finger_scaled_0.8"] = {
        c: torch.cat((predictions[c][:, :3], predictions[c][:, 3:] * 0.8), dim=1)
        for c in range(len(act.CLASSES))
    }
    variants["smooth_5"] = {c: smooth_sequence(predictions[c], 5) for c in range(len(act.CLASSES))}

    print(f"\n{'='*80}")
    print(f"能耗优化可行性（{args.episodes} 回合/变体，种子 {args.base_seed}+）")
    print(f"{'='*80}")
    print(f"{'变体':<20} {'成功率':>9} {'手指行程':>11} {'腕部路径':>11} {'vs 基线耗能':>12}")
    print(f"{'-'*80}")

    report = {}
    base_energy = None
    try:
        for name, seqs in variants.items():
            rows = []
            for index in range(args.episodes):
                class_id = index % len(act.CLASSES)
                rows.append(run_with_seq(env, seqs[class_id], class_id, args.base_seed + index))
            n = len(rows)
            ok = sum(r["success"] for r in rows)
            succ = [r for r in rows if r["success"]]
            finger = float(np.mean([r["finger"] for r in rows]))
            wrist = float(np.mean([r["wrist_path"] for r in rows]))
            # 能耗代理：手指行程 + 腕部路径（归一化后相加）
            energy = finger * 0.3 + wrist * 0.7
            if base_energy is None:
                base_energy = energy
            report[name] = {
                "n": n, "success": ok, "rate": ok / n,
                "finger": finger, "wrist": wrist, "energy": energy,
                "finger_ok": float(np.mean([r["finger"] for r in succ])) if succ else 0.0,
                "wrist_ok": float(np.mean([r["wrist_path"] for r in succ])) if succ else 0.0,
            }
            e_chg = (energy - base_energy) / base_energy * 100
            print(f"{name:<20} {ok:>3}/{n:<2}{ok/n:>5.0%} {finger:>10.3f} "
                  f"{wrist:>10.3f} {e_chg:>+11.1f}%", flush=True)
    finally:
        env.close()

    print(f"{'='*80}\n")

    # 判定：哪些变体在成功率不降的前提下省能
    base = report["baseline"]
    print("判定（成功率允许下降 ≤3pp 视为可接受）：")
    winners = []
    for name, r in report.items():
        if name == "baseline":
            continue
        d_rate = r["rate"] - base["rate"]
        d_energy = (r["energy"] - base["energy"]) / base["energy"]
        if d_rate >= -0.03 and d_energy < -0.05:
            winners.append((name, d_rate, d_energy))
            print(f"  ✓ {name:<20} 成功率 {d_rate:+.0%}  耗能 {d_energy:+.1%}")
        elif d_rate < -0.08:
            print(f"  ✗ {name:<20} 成功率崩了 {d_rate:+.0%}")
        else:
            print(f"  ~ {name:<20} 成功率 {d_rate:+.0%}  耗能 {d_energy:+.1%}")

    print()
    if winners:
        print(f"  存在 {len(winners)} 个可行解 —— 可以不用 RL，直接改动作序列就省能")
    else:
        print("  没有变体能在保持成功率的同时省能 —— 说明 BC-T 的动作已接近必需")
    print(f"{'='*80}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
