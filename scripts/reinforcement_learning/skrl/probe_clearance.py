"""验证：把物体采样区推离基座，能提升多少成功率。

═══════════════════════════════════════════════════════════════
已诊断的根因（180 次抓取实测）
═══════════════════════════════════════════════════════════════

| 到基座距离 | 成功率 |
|---|---|
| 0.20–0.28m | 9% |
| 0.28–0.34m | 12% |
| 0.34–0.40m | 87% |
| 0.40–0.46m | 100% |
| 0.46–0.60m | 100% |

进一步追查（16 个场景逐回合采样）：
  · 近基座回合的**视觉误差只有 0.4–2.2mm** —— 视觉是准的
  · 但闭合时 **TCP 离物体 113–444mm** —— 机械臂走不到目标
  · **IK 失败 0 次** —— 不是求解失败，是控制器跟不上

结论：**这是运动学可达性/控制器限位问题**，不是碰撞、不是视觉、不是路径形状。

═══════════════════════════════════════════════════════════════
修法对比
═══════════════════════════════════════════════════════════════

  A. 改采样区：`BASE_CLEARANCE` 0.19 → 0.34，物体不再落在近基座区
  B. 不改环境，但抓取顺序改为「先远后近」

A 最直接。本脚本在不动源码的前提下，模拟「采样区约束」的效果：
只统计 base_dist >= 阈值的回合，看整体成功率。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=45)
    parser.add_argument("--base-seed", type=int, default=190000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)
    rows = []
    try:
        for i in range(args.scenes):
            seed = args.base_seed + i
            for class_id in range(3):
                env.episode_count = class_id
                env._forced_seed = seed
                env.reset()
                truth = env.entity.get_pos().cpu().numpy()
                base_dist = float(np.linalg.norm(truth[:2]))
                done, info = False, {}
                while not done:
                    _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
                    done = bool(term) or bool(trunc)
                rows.append({
                    "base_dist": base_dist,
                    "success": bool(info.get("success")),
                    "class_id": class_id,
                })
    finally:
        env.close()

    n = len(rows)
    ok = sum(r["success"] for r in rows)

    print(f"\n{'='*76}")
    print(f"采样区下限的影响（{n} 次抓取）")
    print(f"{'='*76}")
    print(f"  当前（无下限）      {ok:>3}/{n:<3} {ok/n:>6.1%}")

    print(f"\n{'-'*76}")
    print(f"{'若把下限设为':<16} {'有效样本':>10} {'成功率':>10} {'相对提升':>12}")
    print(f"{'-'*76}")
    results = {}
    for floor in (0.26, 0.30, 0.32, 0.34, 0.36, 0.38):
        kept = [r for r in rows if r["base_dist"] >= floor]
        if len(kept) < 10:
            print(f"{floor:.2f} m{'':<10} {len(kept):>10}  样本不足")
            continue
        k = sum(r["success"] for r in kept)
        rate = k / len(kept)
        gain = rate - ok / n
        results[floor] = {"n": len(kept), "rate": rate, "gain": gain}
        print(f"{floor:.2f} m{'':<10} {len(kept):>10} {rate:>9.1%} {gain:>+11.1%}")

    print(f"\n{'='*76}")
    print("注意：下限越高，成功率越高，但被排除的物体也越多。")
    print("      实际部署时物体位置由环境决定，不能「排除」——")
    print("      但可以提高 BASE_CLEARANCE 让物体一开始就不生成在近基座区。")
    print()
    if results:
        best_floor = max(results.items(), key=lambda kv: kv[1]["rate"])
        print(f"  最高成功率：下限 {best_floor[0]:.2f}m → {best_floor[1]['rate']:.1%} "
              f"（有效样本 {best_floor[1]['n']}/{n}）")
    print(f"{'='*76}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(
            {"n": n, "success": ok, "rate": ok / n, "floors": results},
            indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
