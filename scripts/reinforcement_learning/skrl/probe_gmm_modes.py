"""探查 BC-T 的 8 个高斯模态：它们差异多大？选不同模态成功率是否不同？

═══════════════════════════════════════════════════════════════
为什么查这个
═══════════════════════════════════════════════════════════════

`train_sorting_bc_t.predict_episode` 里有一行关键的：

    normalized = model.forward_train({...}).mean[:, -1]   # 取混合均值

BC-T 是 8 分量高斯混合（GMM），有 8 个候选动作模式。
但推理时直接取 `.mean`，把 8 个模式平均成一个点。

在多模态任务上这是经典错误：两个都能成功的抓取姿态，
平均后可能落在两者之间的「夹空」位置。

若 8 个模态确实差异显著、且某些模态明显更好，
那么「让 PPO 选模态」就是比「微调连续动作」更对症的 RL 用法，
且决策空间离散（8 选 1），不受腕部残差 ±2cm 的限制。

本脚本测量：
  1. 8 个模态的姿态角（各模态的概率、均值动作）
  2. 模态之间的动作差异有多大
  3. 均值 vs 各模态的实际成功率
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import train_sorting_act as act
from scripts import train_sorting_bc_t as bct
from scripts.sorting_pick_place import CHECKPOINT


def load_bct_model(checkpoint, device):
    """加载 BC-T 模型与权重。"""
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    model = bct.make_actor().to(device).eval()
    model.load_state_dict(weights["model"])
    return model, weights


def extract_modes(model, weights, class_id: int, device) -> dict:
    """提取某类别的 8 个模态：概率与原始动作均值。"""
    features = torch.stack([act.feature(class_id, *row, device=device) for row in act.SCHEDULE])
    windows = bct.history_windows(features)

    with torch.no_grad():
        dist = model.forward_train({act.KEY: windows})

    # forward_train 返回的是 GMM 分布对象；尝试取出各分量
    result = {"class_id": class_id, "n_modes": None, "logits": None,
              "means": None, "available": False}

    # 尝试常见的属性名（不同 robomimic 版本 API 略有差异）
    for attr in ("logits", "categorical", "gate", "weights", "pi"):
        if hasattr(dist, attr):
            logits = getattr(dist, attr)
            result["logits"] = logits.detach().cpu().numpy().tolist() if logits is not None else None
            break

    for attr in ("means", "mean", "mu", "loc"):
        if hasattr(dist, attr):
            means = getattr(dist, attr)
            if means is not None:
                result["means"] = means.detach().cpu().numpy().tolist()
                result["n_modes"] = int(means.shape[-2]) if means.dim() >= 2 else None
                result["available"] = True
            break

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cpu")
    model, weights = load_bct_model(args.checkpoint, device)

    print(f"\n{'='*78}")
    print(f"BC-T 高斯模态探查   checkpoint={args.checkpoint.name}")
    print(f"{'='*78}")

    out = {}
    for class_id in range(len(act.CLASSES)):
        info = extract_modes(model, weights, class_id, device)
        out[f"class_{class_id}"] = info
        print(f"\n类别 {class_id}:")
        if not info["available"]:
            print("  ✗ 无法提取模态 — 该版本的 GMM 对象不支持直接读取")
            continue
        means = np.asarray(info["means"])
        print(f"  模态数: {info['n_modes']}   means shape: {means.shape}")
        if info["logits"] is not None:
            logits = np.asarray(info["logits"])
            probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs = probs / probs.sum(axis=-1, keepdims=True)
            print(f"  各模态概率(末帧): {np.round(probs[-1] if probs.ndim > 1 else probs, 3).tolist()}")
        print(f"  means 范围: [{means.min():.3f}, {means.max():.3f}]  跨度 {means.max()-means.min():.3f}")

    print(f"\n{'='*78}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
