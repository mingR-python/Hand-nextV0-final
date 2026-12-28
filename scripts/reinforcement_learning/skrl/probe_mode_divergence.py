"""测量 BC-T 的 8 个模态之间差异有多大。

若模态差异很小（如 <1cm 腕部位移），选哪个都一样，PPO 选模态没意义。
若差异很大（数厘米以上），选错模态就会失败，PPO 有发挥空间。

关键指标（反归一化到物理单位后）：
  · 腕部位置差异（米）
  · 手指关节差异（弧度）
  · 均值动作到各模态的距离（说明「平均」落在什么位置）
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import train_sorting_act as act
from scripts import train_sorting_bc_t as bct
from scripts.sorting_pick_place import CHECKPOINT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()

    device = torch.device("cpu")
    weights = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = bct.make_actor().to(device).eval()
    model.load_state_dict(weights["model"])
    scale = weights["scale"].cpu().numpy() if torch.is_tensor(weights["scale"]) else np.asarray(weights["scale"])
    center = weights["center"].cpu().numpy() if torch.is_tensor(weights["center"]) else np.asarray(weights["center"])

    print(f"\n{'='*80}")
    print("BC-T 8 个模态之间的物理差异")
    print(f"{'='*80}")
    print(f"scale shape {scale.shape}, center shape {center.shape}")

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
            print(f"类别 {class_id}: 无法读取模态")
            continue

        # means: (125, 8, 19) —— 归一化空间
        m = means.detach().cpu().numpy()
        # 反归一化到物理单位
        phys = m * scale + center  # broadcasting: last dim 19

        print(f"\n类别 {class_id}（means shape {m.shape}）")

        # 模态间的两两差异（在几个关键时间步上）
        for step in (20, 45, 70, 85):
            if step >= phys.shape[0]:
                continue
            frame = phys[step]  # (8, 19)
            wrist = frame[:, :3]
            fingers = frame[:, 3:]

            # 模态间最大距离
            from itertools import combinations
            wrist_d = [np.linalg.norm(wrist[i] - wrist[j]) for i, j in combinations(range(len(wrist)), 2)]
            finger_d = [np.linalg.norm(fingers[i] - fingers[j]) for i, j in combinations(range(len(fingers)), 2)]

            # 均值到各模态的距离
            mean_wrist = wrist.mean(0)
            to_mean_w = [np.linalg.norm(wrist[i] - mean_wrist) for i in range(len(wrist))]

            print(f"  步 {step:>3} 腕部模态间距 max={max(wrist_d)*1000:>6.1f}mm  "
                  f"mean={np.mean(wrist_d)*1000:>6.1f}mm  |  "
                  f"手指 max={max(finger_d):>5.2f}rad  |  "
                  f"均值到各模态 max={max(to_mean_w)*1000:>6.1f}mm")

    print(f"\n{'='*80}")
    print("判读：")
    print("  · 腕部模态间距 > 20mm → 选错模态会导致抓空，PPO 选模态有明确价值")
    print("  · 腕部模态间距 < 5mm  → 模态几乎等价，PPO 选模态无意义")
    print("  · 「均值到各模态」若很大 → 说明当前用的 .mean 落在模态之间的空白处")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
