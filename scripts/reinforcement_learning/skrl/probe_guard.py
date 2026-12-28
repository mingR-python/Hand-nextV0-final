"""验证感知守卫：能否在机械臂运动时稳定跟踪真物体。

对比「原始检测」与「守卫过滤后」在整条轨迹上的表现：
  · 检出数量是否稳定在 3
  · 目标物体的位置误差
  · 真实漂移 vs 测量漂移
"""

from __future__ import annotations

import argparse

import numpy as np

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.perception_guard import PerceptionGuard
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

STEPS = (0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 72)


def nearest(detections, target_xy):
    """选离目标最近、且同形状的检测。"""
    if not detections:
        return None
    return min(detections, key=lambda d: float(np.linalg.norm(np.asarray(d.position_m)[:2] - target_xy)))


def run(episodes: int, base_seed: int) -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color")

    print(f"\n{'='*88}")
    print("感知守卫效果：原始检测 vs 守卫过滤")
    print(f"{'='*88}")
    print(f"{'seed':>6} {'步':>4} {'原始':>5} {'过滤':>5} {'物体真值漂移':>13} "
          f"{'原始测量':>10} {'守卫测量':>10}")
    print(f"{'-'*88}")

    for index in range(episodes):
        env._forced_seed = base_seed + index
        env.reset()
        camera = env.camera
        truth_initial = env.entity.get_pos().cpu().numpy().copy()

        # 用机械臂在观察位时的干净视野建立指纹
        guard = PerceptionGuard()
        clean_frame = env.env._make_obs(render_cameras=True)
        _rgb, (clean, _t) = act._detect(
            clean_frame, camera, shape_color=env.shape_color, table_z=env.env.table_z,
        )
        guard.calibrate(clean)
        print(f"[seed {base_seed+index}] 指纹建立：{len(clean)} 个物体", flush=True)

        done, step = False, 0
        while not done and step <= 75:
            if step in STEPS:
                truth = env.entity.get_pos().cpu().numpy()
                truth_drift = float(np.linalg.norm(truth[:2] - truth_initial[:2]))

                frame = env.env._make_obs(render_cameras=True)
                _r, (raw, _t2) = act._detect(
                    frame, camera, shape_color=env.shape_color, table_z=env.env.table_z,
                )
                filtered = guard.match(raw)

                target_xy = truth_initial[:2]
                raw_pick = nearest([d for d in raw if d.class_id == env.class_id], target_xy)
                flt_pick = nearest([d for d in filtered if d.class_id == env.class_id], target_xy)
                raw_drift = (float(np.linalg.norm(np.asarray(raw_pick.position_m)[:2] - truth_initial[:2]))
                             if raw_pick else -1.0)
                flt_drift = (float(np.linalg.norm(np.asarray(flt_pick.position_m)[:2] - truth_initial[:2]))
                             if flt_pick else -1.0)

                print(f"{base_seed+index:>6} {step:>4} {len(raw):>5} {len(filtered):>5} "
                      f"{truth_drift*1000:>11.1f}mm {raw_drift*1000:>8.1f}mm "
                      f"{flt_drift*1000:>8.1f}mm", flush=True)

            _o, _r, term, trunc, _i = env.step(np.zeros(22, dtype=np.float32))
            done = bool(term) or bool(trunc)
            step += 1

    print(f"{'='*88}\n")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--base-seed", type=int, default=1000)
    args = parser.parse_args()
    run(args.episodes, args.base_seed)


if __name__ == "__main__":
    main()
