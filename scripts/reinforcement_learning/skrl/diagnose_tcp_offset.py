"""定位残差应该修正什么：闭合瞬间 TCP 相对物体的偏差。

对每个失败回合，记录闭合阶段 TCP 与物体中心的相对向量，
判断偏差是否有系统性（可被残差修正）还是随机的。
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def run(episodes: int, base_seed: int) -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")
    # 闭合阶段在 SCHEDULE 里的区间
    from scripts import train_sorting_act as act
    phases = [p for p, _ in act.SCHEDULE]
    close_start = phases.index(2)
    close_end = len(phases) - 1 - phases[::-1].index(2)

    rows = []
    for index in range(episodes):
        env._forced_seed = base_seed + index
        env.reset()
        class_id = env.class_id

        done, info = False, {}
        rel_at_close = []
        tcp_at_close = None
        obj_at_close = None
        step = 0
        while not done:
            # 在闭合阶段采样相对向量（零残差 = 纯 BC-T 轨迹）
            phase = act.SCHEDULE[min(step, len(act.SCHEDULE) - 1)][0]
            obs, _, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
            if close_start <= phase <= close_end:
                tcp = env._last_obs["state"]["gripper"]["tcp_pos"].flatten().cpu().numpy()
                obj = env.entity.get_pos().cpu().numpy()
                rel_at_close.append(tcp - obj)
                tcp_at_close, obj_at_close = tcp, obj
            done = bool(term) or bool(trunc)
            step += 1

        rel = np.asarray(rel_at_close) if rel_at_close else np.zeros((1, 3))
        rows.append({
            "success": bool(info.get("success", False)),
            "class_id": class_id,
            # 闭合阶段 TCP 相对物体的均值偏差（x, y, z）
            "rel_mean": rel.mean(axis=0),
            # 闭合阶段末端速度代理：相邻相对向量差
            "rel_jitter": float(np.abs(np.diff(rel, axis=0)).mean()) if len(rel) > 1 else 0.0,
        })
    env.close()

    print(f"\n{'='*72}")
    print("闭合阶段 TCP 相对物体中心偏差（米），零残差 = 纯 BC-T 轨迹")
    print(f"{'='*72}")
    for label, subset in (("全部", rows),
                          ("成功", [r for r in rows if r["success"]]),
                          ("失败", [r for r in rows if not r["success"]])):
        if not subset:
            continue
        arr = np.stack([r["rel_mean"] for r in subset])
        print(f"\n{label} ({len(subset)} 回合)")
        print(f"  平均偏差 x={arr[:,0].mean():+.4f} y={arr[:,1].mean():+.4f} z={arr[:,2].mean():+.4f}")
        print(f"  标准差   x={arr[:,0].std():.4f}  y={arr[:,1].std():.4f}  z={arr[:,2].std():.4f}")
        print(f"  偏差模长 mean={np.linalg.norm(arr, axis=1).mean():.4f} "
              f"max={np.linalg.norm(arr, axis=1).max():.4f}")

    print(f"\n{'-'*72}")
    print("按形状拆分（失败 / 总数，以及失败回合的平均偏差）")
    by_class = defaultdict(lambda: {"ok": 0, "bad": 0, "rel": []})
    for r in rows:
        slot = by_class[r["class_id"]]
        slot["ok" if r["success"] else "bad"] += 1
        if not r["success"]:
            slot["rel"].append(r["rel_mean"])
    for class_id in sorted(by_class):
        s = by_class[class_id]
        total = s["ok"] + s["bad"]
        line = f"  形状 {class_id}: {s['ok']}/{total} 成功"
        if s["rel"]:
            arr = np.stack(s["rel"])
            line += (f"  失败偏差 x={arr[:,0].mean():+.4f} y={arr[:,1].mean():+.4f} "
                     f"z={arr[:,2].mean():+.4f}  模长={np.linalg.norm(arr,axis=1).mean():.4f}")
        print(line)
    print(f"{'='*72}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--base-seed", type=int, default=1000)
    args = parser.parse_args()
    run(args.episodes, args.base_seed)


if __name__ == "__main__":
    main()
