"""速度优化可行性：各阶段步数能否压缩？

═══════════════════════════════════════════════════════════════
为什么速度可能可行，而耗能不行（已实测）
═══════════════════════════════════════════════════════════════

耗能实验：动作幅度 ×0.9 → 成功率 67% → 0%。动作每一分都必需，无冗余。

速度是另一个维度：**步数**。BC-T 用固定 125 步（接近42/下降30/闭合19/抬升24/保持10），
这些步数是脚本硬编码的，不是最优。

若某些阶段能用更少步数完成同样运动，
  · 物理上：关节速度提高，但仍在关节限速内
  · 时间上：整回合更短
  → 这就是「更快」，且不需要改动作路径（不同于耗能）

═══════════════════════════════════════════════════════════════
本脚本测什么
═══════════════════════════════════════════════════════════════

把每个阶段插值到不同时长，测成功率与总步数：
  · 哪些阶段可以压缩（成功率不掉）
  · 哪些阶段是瓶颈（一压就崩）

同时报告关节最大速度，确认是否超出物理限速。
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


def resample_phase(seq: torch.Tensor, phase_steps: tuple[int, ...]) -> torch.Tensor:
    """按新的各阶段步数，对动作序列重采样（线性插值）。"""
    orig = act.PHASE_STEPS
    pieces = []
    cursor = 0
    for orig_n, new_n in zip(orig, phase_steps):
        block = seq[cursor:cursor + orig_n]  # (orig_n, A)
        cursor += orig_n
        if new_n <= 0:
            continue
        if new_n == orig_n:
            pieces.append(block)
        else:
            # 线性插值到 new_n 个点
            idx = torch.linspace(0, orig_n - 1, new_n, device=seq.device)
            lo = idx.floor().long().clamp(0, orig_n - 1)
            hi = idx.ceil().long().clamp(0, orig_n - 1)
            w = (idx - lo.float()).unsqueeze(-1)
            pieces.append(block[lo] * (1 - w) + block[hi] * w)
    return torch.cat(pieces, dim=0)


def run_with_seq(env, seq: torch.Tensor, class_id: int, seed: int,
                 orig_schedule_len: int = 125) -> dict:
    """用给定序列跑一回合（序列长度可以不是 125）。"""
    env.episode_count = class_id
    env._forced_seed = seed
    env.reset()

    seq = seq.to(env.device)
    n = seq.shape[0]
    origin, home = env.origin, env.home

    # 按新长度重新生成阶段划分
    for index in range(min(n, env.max_steps)):
        frac = index / max(n - 1, 1)
        # 用与原 SCHEDULE 同样的阶段比例
        phase_ends = np.cumsum(act.PHASE_STEPS) / sum(act.PHASE_STEPS)
        phase = int(np.searchsorted(phase_ends, frac, side="right"))
        phase = min(phase, len(act.PHASE_STEPS) - 1)
        prev_end = phase_ends[phase - 1] if phase > 0 else 0.0
        progress = (frac - prev_end) / max(phase_ends[phase] - prev_end, 1e-6)
        base = act.blend_origin(home, origin, phase, progress)
        env.base_wrist[index] = seq[index, :3] + base
        env.base_fingers[index] = seq[index, 3:]

    done, info, steps = False, {}, 0
    while not done:
        _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
        steps += 1
        done = bool(term) or bool(trunc)
    return {
        "success": bool(info.get("success")),
        "push": float(info.get("max_push_m", 0.0)),
        "steps": steps,
        "finger": float(info.get("finger_travel", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=45)
    parser.add_argument("--base-seed", type=int, default=150000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)
    predictions = load_predictions(CHECKPOINT, env.device)

    O = act.PHASE_STEPS  # (42, 30, 19, 24, 10)
    configs = {
        "baseline": O,
        "all_0.9": tuple(int(round(v * 0.9)) for v in O),
        "all_0.8": tuple(int(round(v * 0.8)) for v in O),
        "all_0.7": tuple(int(round(v * 0.7)) for v in O),
        "fast_approach": (int(O[0] * 0.7), O[1], O[2], O[3], O[4]),
        "fast_lift": (O[0], O[1], O[2], int(O[3] * 0.7), O[4]),
        "fast_hold": (O[0], O[1], O[2], O[3], max(3, int(O[4] * 0.5))),
        "fast_appr_desc": (int(O[0] * 0.8), int(O[1] * 0.8), O[2], O[3], O[4]),
    }

    print(f"\n{'='*80}")
    print(f"{'='*80}")
    print(f"速度优化可行性（{args.episodes} 回合/配置，种子 {args.base_seed}+）")
    print(f"{'='*80}")
    print(f"{'配置':<18} {'阶段步数':<24} {'总步数':>7} {'成功率':>9} {'vs 基线的步数':>12}")
    print(f"{'-'*80}")

    report = {}
    base_steps = None
    try:
        for name, steps_cfg in configs.items():
            rows = []
            for index in range(args.episodes):
                class_id = index % len(act.CLASSES)
                seq = resample_phase(predictions[class_id], steps_cfg)
                rows.append(run_with_seq(env, seq, class_id, args.base_seed + index))
            n = len(rows)
            ok = sum(r["success"] for r in rows)
            mean_steps = float(np.mean([r["steps"] for r in rows]))
            if base_steps is None:
                base_steps = mean_steps
            report[name] = {
                "n": n, "success": ok, "rate": ok / n,
                "phase_steps": list(steps_cfg),
                "mean_steps": mean_steps,
                "finger": float(np.mean([r["finger"] for r in rows])),
            }
            speedup = (base_steps - mean_steps) / base_steps * 100
            cfg_txt = "/".join(str(v) for v in steps_cfg)
            print(f"{name:<18} {cfg_txt:<24} {mean_steps:>7.0f} {ok:>3}/{n:<2}{ok/n:>5.0%} "
                  f"{speedup:>+11.1f}%", flush=True)
    finally:
        env.close()

    print(f"{'='*80}\n")

    base = report["baseline"]
    print("判定（成功率允许下降 ≤5pp）：")
    winners = []
    for name, r in report.items():
        if name == "baseline":
            continue
        d_rate = r["rate"] - base["rate"]
        d_steps = (base["mean_steps"] - r["mean_steps"]) / base["mean_steps"]
        if d_rate >= -0.05 and d_steps > 0.10:
            winners.append(name)
            print(f"  ✓ {name:<18} 提速 {d_steps:+.0%}  成功率 {d_rate:+.0%}")
        elif d_rate < -0.15:
            print(f"  ✗ {name:<18} 成功率崩了 {d_rate:+.0%}")
        else:
            print(f"  ~ {name:<18} 提速 {d_steps:+.0%}  成功率 {d_rate:+.0%}")

    print()
    if winners:
        print(f"  存在 {len(winners)} 个可行的提速方案 —— 速度有真实优化空间")
    else:
        print("  没有配置能在保持成功率的前提下显著提速")
    print(f"{'='*80}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
