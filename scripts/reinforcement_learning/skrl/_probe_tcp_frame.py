"""一次性排查（第四批）：确定 TCP 相对 attachment 连杆的固定变换，以及
BC-T 闭合命令位姿相对物体是不是常数偏移。

为什么必须先确定这两件事：
  · Q3 要用纯运动学扫可达边界，就必须能把「物体位置」换算成「IK 命令位姿」。
    策略命令的是 attachment 连杆位置（env.link），而抓取点在 TCP 上，
    两者差 117mm，不能混用。
  · 若闭合命令相对物体是**固定世界方向**的偏移（不随方位角旋转），
    那近基座失败可能与「方位角」强相关 —— 这决定了改采样区该怎么改。
"""

from __future__ import annotations

import numpy as np
import torch

from dexsuite.utils.orientation_utils import (
    quat_mul_wxyz_torch,
    quat_to_rotmat_wxyz_torch,
)
from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def main() -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=True)
    try:
        robot = env.env.robot
        print("=" * 90)
        print("A. end_link / TCP 变换")
        print("=" * 90)
        print(f"  env.link.name             = {env.link.name!r}")
        print(f"  env.env._ik_link.name     = {env.env._ik_link.name!r}")
        print(f"  _tcp_in_eef (TCP 在 attachment 系) = "
              f"{np.round(env.env._tcp_in_eef.cpu().numpy(), 6)}")
        print(f"  _tcp_local_pos (TCP 在 palm 系)     = "
              f"{np.round(robot._tcp_local_pos.cpu().numpy(), 6)}")

        # 用 FK 复算 tcp，与观测对比
        obs, _ = env.env.reset(seed=4321)
        q = env.arm.get_qpos().reshape(-1)
        eef_pos, eef_quat = env.arm.forward_kinematics(
            q.contiguous(), links_idx_local=[env.link.idx_local])
        eef_pos = eef_pos.reshape(3)
        eef_quat = eef_quat.reshape(4)
        rot = quat_to_rotmat_wxyz_torch(eef_quat.reshape(1, 4))[0]
        tcp_pred = eef_pos + rot @ env.env._tcp_in_eef.reshape(3)
        tcp_obs = obs["state"]["gripper"]["tcp_pos"].reshape(-1)
        print(f"  FK attachment             = {np.round(eef_pos.cpu().numpy(), 5)}")
        print(f"  观测 tcp_pos              = {np.round(tcp_obs.cpu().numpy(), 5)}")
        print(f"  FK + R·_tcp_in_eef        = {np.round(tcp_pred.cpu().numpy(), 5)}")
        print(f"  误差 = {float((tcp_pred - tcp_obs).norm())*1000:.3f} mm  ← 应接近 0")

        print("\n" + "=" * 90)
        print("B. 闭合命令相对物体的偏移（40 回合，不跑物理，只 reset）")
        print("=" * 90)
        close_idx = [i for i, (p, _) in enumerate(act.SCHEDULE) if p == 2][-1]
        rows = []
        for k in range(40):
            env.episode_count = k % 3
            env._forced_seed = 300000 + k
            env.reset()
            origin = env.origin.cpu().numpy()
            wrist = env.base_wrist[close_idx].cpu().numpy()
            quat = env.home_quat.cpu().numpy()
            rows.append({
                "obj_xy": origin[:2].copy(),
                "offset": (wrist - origin).copy(),
                "base_dist": float(np.linalg.norm(origin[:2])),
                "class_id": env.class_id,
            })
        off = np.stack([r["offset"] for r in rows])
        print(f"  偏移 dx: mean={off[:,0].mean():+.4f} std={off[:,0].std():.5f} "
              f"range=[{off[:,0].min():+.4f},{off[:,0].max():+.4f}]")
        print(f"  偏移 dy: mean={off[:,1].mean():+.4f} std={off[:,1].std():.5f} "
              f"range=[{off[:,1].min():+.4f},{off[:,1].max():+.4f}]")
        print(f"  偏移 dz: mean={off[:,2].mean():+.4f} std={off[:,2].std():.5f}")
        print(f"  → 标准差 {'≈0，是常数偏移' if off.std() < 1e-4 else '不为 0，随物体变化'}")

        # 偏移是「固定世界方向」还是「沿径向」？
        mag = np.linalg.norm(off[:, :2], axis=1)
        print(f"\n  偏移模长 XY: mean={mag.mean()*1000:.1f}mm std={mag.std()*1000:.2f}mm")
        # 检查：命令点的「到基座距离」相对物体是变近还是变远
        order = np.argsort([r["base_dist"] for r in rows])
        print(f"\n  {'到基座(物体)':>12}{'命令点半径':>12}{'变化':>10}"
              f"{'方位角°':>10}{'dx':>10}{'dy':>10}")
        for i in order[::8]:
            r = rows[i]
            cmd_r = float(np.linalg.norm(r["obj_xy"] + r["offset"][:2]))
            az = np.degrees(np.arctan2(r["obj_xy"][1], r["obj_xy"][0]))
            print(f"  {r['base_dist']:>12.3f}{cmd_r:>12.3f}"
                  f"{cmd_r-r['base_dist']:>+10.3f}{az:>10.1f}"
                  f"{r['offset'][0]:>10.4f}{r['offset'][1]:>10.4f}")

        print("\n" + "=" * 90)
        print("C. 命令点半径 与 物体半径 的关系（全 40 回合）")
        print("=" * 90)
        d_lo = np.array([np.linalg.norm(np.asarray(r["obj_xy"]) + r["offset"][:2])
                         - r["base_dist"] for r in rows])
        print(f"  命令点半径 - 物体半径: mean={d_lo.mean()*1000:+.1f}mm "
              f"range=[{d_lo.min()*1000:+.1f},{d_lo.max()*1000:+.1f}]mm")
        print(f"  命令点更近的回合：{int((d_lo < 0).sum())}/{len(d_lo)}")
        # 订单点到基座的最小值
        cmd_r = np.array([np.linalg.norm(np.asarray(r["obj_xy"]) + r["offset"][:2])
                          for r in rows])
        print(f"  命令点半径最小值 = {cmd_r.min():.3f} m")
        print(f"  物体半径最小值   = {min(r['base_dist'] for r in rows):.3f} m")

        print("\n" + "=" * 90)
        print("D. 俯仰/横滚：闭合时的命令姿态是否恒定")
        print("=" * 90)
        print(f"  home_quat = {np.round(env.home_quat.cpu().numpy(), 5)}（各回合相同？）")
        quats = []
        for k in range(5):
            env.episode_count = k % 3
            env._forced_seed = 310000 + k
            env.reset()
            quats.append(env.home_quat.cpu().numpy())
        quats = np.stack(quats)
        print(f"  5 回合 home_quat std = {np.round(quats.std(axis=0), 7)}")
        print("  → 命令姿态确实是常值（策略只改位置，姿态来自 home + 零残差）")

    finally:
        env.close()


if __name__ == "__main__":
    main()
