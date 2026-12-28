"""一次性排查（第三批）：命令位姿为何会离物体 200mm 以上。

Q1 冒烟测试里出现两类失败：
  · seed=210000：IK 解可达（err_ik=0），控制器跟不上（err_ctrl=124mm）
  · seed=210001：控制器跟得很好（err_ctrl=0.7mm），但**命令位姿本身**
    离物体 216mm —— 目标从一开始就是错的

第二种如果成立，比「机械臂走不到」更根本，必须先分清是
  (a) 视觉 detection 与 match_reference 匹配的实体不是同一件物体
  (b) BC-T 网络预测的腕部偏移本身就有 200mm 那么大
  (c) origin 用了别的量
"""

from __future__ import annotations

import numpy as np

from dexsuite.environments.single.sorting.grasp_expert import (
    match_reference,
    rank_detections,
)
from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def main() -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=True)
    try:
        for seed in (210000, 210001, 12346):
            for class_id in (0, 1):
                env.episode_count = class_id
                env._forced_seed = seed
                env.reset()
                det = env.detection
                ent = env.entity
                det_xy = np.asarray(det.position_m[:2], dtype=float)
                ent_xy = ent.get_pos().cpu().numpy()[:2]
                origin_xy = env.origin.cpu().numpy()[:2]
                pred = env.predictions[class_id]  # (125, 19)
                pred_xy = pred[:, :2].cpu().numpy()

                # 场景里所有物体与视觉检测的对应关系
                allpos = np.stack([e.get_pos().cpu().numpy() for e in env.env.objects])
                obj_id = int(ent.get_idx()) if hasattr(ent, "get_idx") else -1
                ids = [e.idx for e in env.env.objects]
                slot = ids.index(ent.idx) if ent.idx in ids else -1

                print("=" * 90)
                print(f"seed={seed} class={class_id}  实体槽位={slot}/{len(ids)}")
                print(f"  视觉 detection.position_m XY = {np.round(det_xy, 4)}")
                print(f"  匹配实体  get_pos()     XY = {np.round(ent_xy, 4)}")
                print(f"  |视觉 - 实体| = {np.linalg.norm(det_xy-ent_xy)*1000:.1f} mm  "
                      f"← 若大则匹配错了")
                print(f"  env.origin XY = {np.round(origin_xy, 4)}")
                print(f"  |origin - 实体| = "
                      f"{np.linalg.norm(origin_xy-ent_xy)*1000:.1f} mm")
                # 闭合阶段的命令位姿（phase 2）
                close_idx = [i for i, (p, _) in enumerate(act.SCHEDULE) if p == 2]
                last_close = env.base_wrist[close_idx[-1]].cpu().numpy()
                print(f"  闭合末 base_wrist = {np.round(last_close, 4)}")
                print(f"  |base_wrist - origin| XY = "
                      f"{np.linalg.norm(last_close[:2]-origin_xy)*1000:.1f} mm  ← 网络偏移")
                print(f"  |base_wrist - 实体|  XY = "
                      f"{np.linalg.norm(last_close[:2]-ent_xy)*1000:.1f} mm  ← 端到端")
                print(f"  BC-T 预测 XY 偏移范围 = x[{pred_xy[:,0].min():+.4f},"
                      f"{pred_xy[:,0].max():+.4f}] "
                      f"y[{pred_xy[:,1].min():+.4f},{pred_xy[:,1].max():+.4f}]")
                print(f"  预测末端 XY 偏移 = {np.round(pred_xy[-1], 4)}")
                # 所有物体位置，看匹配是否最近
                d_all = np.linalg.norm(allpos[:, :2] - det_xy, axis=1)
                print(f"  视觉点到 9 件物体的距离(mm) = {np.round(d_all*1000, 1)}")
                print(f"  最近的是槽位 {int(np.argmin(d_all))}，"
                      f"匹配到的是槽位 {slot}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
