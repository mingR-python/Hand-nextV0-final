"""测量 BC-T 动作的冗余度：有多少可以省掉的运动？

这是「用 PPO 让动作最简、耗能最少」的可行性前提。

═══════════════════════════════════════════════════════════════
为什么 BC-T 一定有冗余
═══════════════════════════════════════════════════════════════

BC-T 是模仿人类示范训练出来的。示范者的动作不会是最优的——
包含多余的关节调节、往复摆动、不必要的抬升高度。

模仿学习会把这些低效动作**全部照搬**，因为它只学「怎么做」，
不关心「能不能更省」。

RL 恰恰相反：给它一个能耗惩罚，它会把冗余动作压掉。

═══════════════════════════════════════════════════════════════
本脚本测量什么
═══════════════════════════════════════════════════════════════

  1. 总路径长度：腕部轨迹的累计移动距离
  2. 关节总行程：16 个手指关节的累计角度变化
  3. 方向反转次数：轨迹中「折返」的次数（冗余的典型标志）
  4. 抬升高度峰值：是否抬得比必要的高
  5. 时间占比：各阶段步数分布

如果这些指标显示明显冗余，那么 PPO 就有明确的优化空间，
且不需要改变成功率。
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


def load_sequences(checkpoint, device):
    """加载 BC-T 每个类别的默认动作序列（取均值，与生产一致）。"""
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    model = bct.make_actor().to(device).eval()
    model.load_state_dict(weights["model"])
    out = []
    for class_id in range(len(act.CLASSES)):
        features = torch.stack([act.feature(class_id, *row, device=device) for row in act.SCHEDULE])
        windows = bct.history_windows(features)
        with torch.no_grad():
            dist = model.forward_train({act.KEY: windows})
        normalized = dist.mean[:, -1]
        seq = act.smooth_prediction(normalized * weights["scale"] + weights["center"])
        out.append(seq.cpu().numpy())
    return out, weights


def analyze(seq: np.ndarray, class_id: int) -> dict:
    """分析单条动作序列的效率指标。"""
    wrist = seq[:, :3]   # (T, 3) 相对腕部位移
    fingers = seq[:, 3:]  # (T, 16)

    # 1. 腕部累计路径长度
    steps = np.linalg.norm(np.diff(wrist, axis=0), axis=1)
    path_len = float(steps.sum())

    # 2. 手指关节累计行程
    finger_travel = float(np.abs(np.diff(fingers, axis=0)).sum())

    # 3. 方向反转次数（折返 = 冗余动作）
    reversals = 0
    for axis in range(3):
        d = np.diff(wrist[:, axis])
        signs = np.sign(d)
        # 忽略接近零的抖动
        signs = signs[np.abs(d) > 1e-4]
        if len(signs) > 1:
            reversals += int((np.diff(signs) != 0).sum())

    # 4. 腕部各轴的最大行程（抬升高度等）
    spans = (wrist.max(axis=0) - wrist.min(axis=0)).tolist()

    # 5. 各阶段腕部移动量
    phase_ends = np.cumsum(act.PHASE_STEPS)
    phase_moves = []
    start = 0
    for end in phase_ends:
        seg = wrist[start:end]
        phase_moves.append(float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else 0.0)
        start = end

    return {
        "class_id": class_id,
        "path_length": path_len,
        "finger_travel": finger_travel,
        "reversals": reversals,
        "wrist_spans": spans,
        "phase_moves": phase_moves,
        "n_steps": len(seq),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cpu")
    seqs, weights = load_sequences(args.checkpoint, device)

    print(f"\n{'='*80}")
    print("BC-T 动作冗余度分析")
    print(f"{'='*80}")

    report = {"classes": []}
    for class_id, seq in enumerate(seqs):
        info = analyze(seq, class_id)
        report["classes"].append(info)
        print(f"\n类别 {class_id}（{info['n_steps']} 步）")
        print(f"  腕部累计路径长度    {info['path_length']*1000:>8.1f} mm")
        print(f"  手指累计关节行程    {info['finger_travel']:>8.2f} rad")
        print(f"  方向反转（折返）    {info['reversals']:>8d} 次")
        print(f"  腕部各轴行程 x/y/z  "
              f"{info['wrist_spans'][0]*1000:>6.1f} / {info['wrist_spans'][1]*1000:>6.1f} / "
              f"{info['wrist_spans'][2]*1000:>6.1f} mm")
        names = ("接近", "下降", "闭合", "抬升", "保持")
        detail = "  ".join(f"{n}:{m*1000:.0f}mm" for n, m in zip(names, info["phase_moves"]))
        print(f"  各阶段移动量        {detail}")

    # 汇总判读
    print(f"\n{'='*80}")
    print("判读：")
    avg_path = np.mean([c["path_length"] for c in report["classes"]])
    avg_rev = np.mean([c["reversals"] for c in report["classes"]])
    avg_finger = np.mean([c["finger_travel"] for c in report["classes"]])
    print(f"  平均腕部路径   {avg_path*1000:.1f} mm")
    print(f"  平均方向反转   {avg_rev:.1f} 次")
    print(f"  平均手指行程   {avg_finger:.2f} rad")
    print()
    if avg_rev > 4:
        print(f"  ✓ 存在明显折返（平均 {avg_rev:.0f} 次方向反转）—— 动作有冗余，可优化")
    elif avg_rev > 2:
        print(f"  ~ 轻度折返（{avg_rev:.0f} 次）—— 有一定优化空间")
    else:
        print(f"  ✗ 折返很少（{avg_rev:.0f} 次）—— 轨迹本身已较简洁")
    print(f"\n  参考：抓取所需的最小腕部移动 = 从 home 到物体 + 抬升 5cm")
    print(f"        （物体距 home 约 0.5m，故理论最小路径约 550mm）")
    if avg_path > 0.60:
        print(f"  → 实际 {avg_path*1000:.0f}mm 超出理论最小值 {avg_path*1000-550:.0f}mm，有压缩空间")
    print(f"{'='*80}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
