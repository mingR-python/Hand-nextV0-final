"""验证：BC-T 的 8 个高斯模态，选不同模态成功率是否不同？

这是「让 PPO 选模态」方案的可行性前提：
  · 若 8 个模态成功率都差不多 → 选哪个无所谓，方案无意义
  · 若某些模态明显更好 → PPO 学会选它就有价值

同时对比当前默认做法（取 .mean），验证「平均化」是否真的损害性能。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import train_sorting_act as act
from scripts import train_sorting_bc_t as bct
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv
from scripts.sorting_pick_place import CHECKPOINT


def extract_all_modes(model, weights, device) -> list[dict]:
    """为每个类别提取 8 个模态的完整动作序列（已反归一化+平滑）。"""
    scale = weights["scale"]
    center = weights["center"]
    out = []
    for class_id in range(len(act.CLASSES)):
        features = torch.stack([act.feature(class_id, *row, device=device) for row in act.SCHEDULE])
        windows = bct.history_windows(features)
        with torch.no_grad():
            dist = model.forward_train({act.KEY: windows})

        means = None
        for attr in ("means", "mean", "mu", "loc"):
            if hasattr(dist, attr) and getattr(dist, attr) is not None:
                means = getattr(dist, attr)
                break
        if means is None:
            raise RuntimeError("无法读取模态")

        # means: (T, M, A) —— 取每个模态的完整序列
        m = means.detach()  # (T, M, A)
        n_modes = m.shape[1]
        sequences = []
        for k in range(n_modes):
            seq = m[:, k, :]  # (T, A)
            seq = act.smooth_prediction(seq * scale + center)
            sequences.append(seq.cpu().numpy())
        # 默认做法：取均值
        mean_seq = act.smooth_prediction(m.mean(dim=1) * scale + center).cpu().numpy()
        out.append({"class_id": class_id, "modes": sequences, "mean": mean_seq,
                    "n_modes": n_modes})
    return out


def run_with_sequence(env, seq_set, class_id: int, seed: int, use_mean: bool, mode_idx: int) -> dict:
    """用给定的动作序列（而非 BC-T 默认）跑一个回合。"""
    env.episode_count = class_id
    env._forced_seed = seed
    env.reset()

    # 替换 base_fingers/base_wrist：只保留动作序列里的相对部分
    entry = seq_set[class_id]
    seq = entry["mean"] if use_mean else entry["modes"][mode_idx]
    seq = torch.as_tensor(seq, dtype=torch.float32, device=env.device)

    origin = env.origin
    home = env.home
    for index in range(env.max_steps):
        phase, progress = act.SCHEDULE[index]
        base = act.blend_origin(home, origin, phase, progress)
        env.base_wrist[index] = seq[index, :3] + base
        env.base_fingers[index] = seq[index, 3:]

    done, info = False, {}
    while not done:
        _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
        done = bool(term) or bool(trunc)
    return {"success": bool(info.get("success")),
            "push": float(info.get("max_push_m", 0.0))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--base-seed", type=int, default=90000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cpu")
    weights = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = bct.make_actor().to(device).eval()
    model.load_state_dict(weights["model"])
    seq_set = extract_all_modes(model, weights, device)
    n_modes = seq_set[0]["n_modes"]
    print(f"提取到 {n_modes} 个模态，开始评估", flush=True)

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)
    report = {}
    try:
        # 先测当前默认（取均值）
        rows = []
        for index in range(args.episodes):
            cid = index % len(act.CLASSES)
            r = run_with_sequence(env, seq_set, cid, args.base_seed + index, use_mean=True, mode_idx=0)
            rows.append(r)
        mean_rate = sum(r["success"] for r in rows) / len(rows)
        report["mean"] = {"rate": mean_rate, "n": len(rows)}
        print(f"\n{'='*70}")
        print(f"当前默认（取 8 模态均值）: {sum(r['success'] for r in rows)}/{len(rows)} "
              f"({mean_rate:.0%})", flush=True)

        # 逐模态测
        print(f"\n{'模态':>4} {'成功率':>10} {'vs 均值':>10} {'平均推开':>11}")
        print(f"{'-'*70}")
        for k in range(n_modes):
            rows = []
            for index in range(args.episodes):
                cid = index % len(act.CLASSES)
                r = run_with_sequence(env, seq_set, cid, args.base_seed + index,
                                      use_mean=False, mode_idx=k)
                rows.append(r)
            rate = sum(r["success"] for r in rows) / len(rows)
            push = np.mean([r["push"] for r in rows])
            report[f"mode_{k}"] = {"rate": rate, "push": push, "n": len(rows)}
            print(f"{k:>4} {rate:>9.0%} {rate-mean_rate:>+9.0%} {push*1000:>9.1f}mm", flush=True)
    finally:
        env.close()

    print(f"\n{'='*70}")
    rates = [v["rate"] for k, v in report.items() if k != "mean"]
    print(f"判定：")
    print(f"  均值        {mean_rate:.0%}")
    print(f"  模态最好    {max(rates):.0%}  (模态 {rates.index(max(rates))})")
    print(f"  模态最差    {min(rates):.0%}  (模态 {rates.index(min(rates))})")
    print(f"  模态间极差  {max(rates)-min(rates):.0%}")
    if max(rates) - min(rates) > 0.15:
        print(f"  ✓ 模态间差异显著 —— PPO 选模态有明确价值")
        if max(rates) > mean_rate + 0.05:
            print(f"  ✓ 且最佳模态优于均值 {max(rates)-mean_rate:+.0%} —— 当前平均化确实有损失")
    elif max(rates) - min(rates) > 0.05:
        print(f"  ~ 模态间有小差异，价值有限")
    else:
        print(f"  ✗ 模态几乎等价，选模态无意义")
    print(f"{'='*70}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
