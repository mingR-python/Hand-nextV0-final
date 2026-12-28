"""纯 BC 优化实验：改变模态选择方式，不改模型权重。

═══════════════════════════════════════════════════════════════
发现
═══════════════════════════════════════════════════════════════

`train_sorting_bc_t.py:166` 推理时执行：

    normalized = model.forward_train({...}).mean[:, -1]

BC-T 是 8 分量高斯混合，但有 8 个候选模式，推理直接取算术平均。
实测这 8 个模式的腕部位置相差 40~250mm，而「均值」离最近模式有 55~155mm
—— 落在 8 个候选都没选的空白处。

在多模态抓取任务上，把两个都能成功的姿态平均，可能落在夹空的位置。

═══════════════════════════════════════════════════════════════
本脚本对比四种模态选择策略
═══════════════════════════════════════════════════════════════

  mean        当前做法：8 个模式算术平均
  argmax      选概率最高的模式
  median      选各维度的中位数（比均值稳健）
  best_single 选「最接近物体中心」的模式（几何启发）

所有策略都直接用现有 bc-t.pt 权重，不重训。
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


def load_mode_sequences(checkpoint, device):
    """返回每个类别的 8 个模式序列 + 概率。"""
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    model = bct.make_actor().to(device).eval()
    model.load_state_dict(weights["model"])
    scale, center = weights["scale"], weights["center"]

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
        logits = None
        for attr in ("logits", "categorical", "gate", "weights", "pi"):
            if hasattr(dist, attr) and getattr(dist, attr) is not None:
                logits = getattr(dist, attr)
                break

        m = means.detach()  # (T, M, A)
        n_modes = m.shape[1]

        # 反归一化每个模式（不额外 smooth，保持与生产一致性由调用方决定）
        seqs = [(m[:, k, :] * scale + center) for k in range(n_modes)]

        probs = None
        if logits is not None:
            lg = logits.detach()
            probs = torch.softmax(lg, dim=-1)

        out.append({"class_id": class_id, "seqs": seqs, "probs": probs,
                    "raw_means": m, "scale": scale, "center": center})
    return out, weights


def select_sequence(entry, strategy: str, object_pos=None, home=None) -> torch.Tensor:
    """按策略选出一条动作序列（未平滑）。"""
    seqs = entry["seqs"]
    n = len(seqs)

    if strategy == "mean":
        chosen = torch.stack(seqs, dim=0).mean(dim=0)
    elif strategy == "argmax":
        if entry["probs"] is None:
            chosen = seqs[0]
        else:
            # 用最后一步的概率决定整个序列用哪个模式（保持一致性）
            k = int(torch.argmax(entry["probs"][-1]).item())
            chosen = seqs[k]
    elif strategy == "median":
        chosen = torch.stack(seqs, dim=0).median(dim=0).values
    elif strategy == "best_single":
        # 几何启发：选末端位置最接近物体的模式
        if object_pos is None or home is None:
            chosen = seqs[0]
        else:
            target = torch.as_tensor(object_pos, dtype=torch.float32, device=seqs[0].device)
            best_k, best_d = 0, float("inf")
            for k in range(n):
                # 用序列末段的腕部位置代表该模式的落点
                landing = seqs[k][-1, :3]
                d = float((landing - target).norm())
                if d < best_d:
                    best_k, best_d = k, d
            chosen = seqs[best_k]
    else:
        raise ValueError(f"未知策略 {strategy}")
    return chosen


def run_episode(env, seq: torch.Tensor, class_id: int, seed: int) -> dict:
    """用指定序列跑一个回合（替换 base_wrist/base_fingers 的相对部分）。

    seq 传进来时必须已经反归一化、且**未**做过 smooth_prediction。
    投影只在这里做一次，与生产流程 train_sorting_bc_t.predict_episode 一致。
    """
    env.episode_count = class_id
    env._forced_seed = seed
    env.reset()

    seq = seq.to(env.device)
    smoothed = act.smooth_prediction(seq)  # 唯一的投影，与生产一致
    origin, home = env.origin, env.home

    for index in range(env.max_steps):
        phase, progress = act.SCHEDULE[index]
        base = act.blend_origin(home, origin, phase, progress)
        env.base_wrist[index] = smoothed[index, :3] + base
        env.base_fingers[index] = smoothed[index, 3:]

    done, info = False, {}
    while not done:
        _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
        done = bool(term) or bool(trunc)
    return {
        "success": bool(info.get("success")),
        "push": float(info.get("max_push_m", 0.0)),
        "finger_travel": float(info.get("finger_travel", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--episodes", type=int, default=60, help="每个策略的回合数（会轮换3类）")
    parser.add_argument("--base-seed", type=int, default=110000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cpu")
    entries, weights = load_mode_sequences(args.checkpoint, device)
    print(f"加载 {len(entries)} 个类别，每类 {len(entries[0]['seqs'])} 个模式", flush=True)

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)

    strategies = ("mean", "argmax", "median", "best_single")
    report = {}

    print(f"\n{'='*74}")
    print(f"模态选择策略对比（{args.episodes} 回合/策略，种子 {args.base_seed}+）")
    print(f"{'='*74}")
    print(f"{'策略':<14} {'成功率':>10} {'平均推开':>11} {'手指行程':>11}")
    print(f"{'-'*74}")

    try:
        for strategy in strategies:
            rows = []
            for index in range(args.episodes):
                class_id = index % len(act.CLASSES)
                entry = entries[class_id]
                # best_single 需要物体位置：先 reset 拿场景信息
                object_pos = home = None
                if strategy == "best_single":
                    env.episode_count = class_id
                    env._forced_seed = args.base_seed + index
                    env.reset()
                    object_pos = env.entity.get_pos().cpu().numpy()
                    home = env.home.cpu().numpy()

                seq = select_sequence(entry, strategy, object_pos, home)
                rows.append(run_episode(env, seq, class_id, args.base_seed + index))

            n = len(rows)
            ok = sum(r["success"] for r in rows)
            report[strategy] = {
                "n": n, "success": ok, "rate": ok / n,
                "mean_push": float(np.mean([r["push"] for r in rows])),
                "mean_finger": float(np.mean([r["finger_travel"] for r in rows])),
            }
            print(f"{strategy:<14} {ok:>4}/{n:<3}{ok/n:>5.0%} "
                  f"{report[strategy]['mean_push']*1000:>9.1f}mm "
                  f"{report[strategy]['mean_finger']:>10.2f}rad", flush=True)
    finally:
        env.close()

    print(f"{'='*74}\n")
    base = report["mean"]["rate"]
    best = max((s for s in strategies if s != "mean"), key=lambda s: report[s]["rate"])
    gain = report[best]["rate"] - base
    print("结论：")
    print(f"  当前做法(mean)  {base:.0%}")
    print(f"  最佳替代({best}) {report[best]['rate']:.0%}  ({gain:+.0%})")
    if gain > 0.05:
        print(f"  ✓ 仅改模态选择就能提升 {gain:.0%}，无需重训模型")
    elif gain > 0:
        print(f"  ~ 有小幅提升（{gain:+.0%}），但在噪声范围内")
    else:
        print(f"  ✗ 没有替代策略优于均值")
    print(f"{'='*74}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
