"""一次性排查脚本（第二批）：确认命令位姿约定与 TCP 解析式。

为什么需要：
  Q1 要比较「IK 目标关节」与「实际关节」，Q3 要用纯运动学扫可达边界，
  两者都必须先确定「策略到底把哪个连杆命令到哪个位置」。

策略里（residual_grasp_env.step）：
    wrist = base_wrist[index] + delta[:3] * 2cm
    robust_solve(arm, link, quat, qpos, wrist)
  base_wrist = 预测腕部位移 + blend_origin(home, origin, phase, progress)
  其中 home = eef_pos（attachment 连杆位置），origin = 物体中心。

但抓取真正发生在 TCP（gripper.root_link + tcp_local），home 时
  eef = [0.307, 0, 0.590]，tcp = [0.377, 0, 0.495] —— 差 117mm。
所以必须确认：
  1. base_wrist 在五个阶段各是多少（尤其 z）
  2. tcp_local 偏移的解析式能不能复现观测到的 tcp_pos
  3. 采样失败时 RuntimeError 是否会向上抛
"""

from __future__ import annotations

import numpy as np
import torch

from dexsuite.environments.single.sorting import layout
from dexsuite.utils.orientation_utils import quat_to_rotmat_wxyz_torch
from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def main() -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)
    try:
        for seed in (12345, 12346):
            env._forced_seed = seed
            env.reset()
            print("=" * 78)
            print(f"seed={seed}  class_id={env.class_id}  obj={env.entity.get_pos().cpu().numpy()}")
            print(f"  home eef  = {env.home.cpu().numpy()}")
            print(f"  home quat = {env.home_quat.cpu().numpy()}")
            print(f"  origin    = {env.origin.cpu().numpy()}  (物体中心, z 被 clamp)")
            print(f"  base_dist = {np.linalg.norm(env.origin.cpu().numpy()[:2]):.3f}")
            print(f"\n  {'idx':>4} {'phase':>6} {'prog':>6}   wrist target (attachment 连杆位置)")
            for i in (0, 20, 41, 42, 60, 71, 72, 80, 90, 91, 100, 114, 115, 124):
                ph, pr = act.SCHEDULE[i]
                print(f"  {i:>4} {ph:>6} {pr:>6.2f}   "
                      f"{np.round(env.base_wrist[i].cpu().numpy(), 4)}")
            print(f"\n  base_wrist z 范围: "
                  f"{min(float(w[2]) for w in env.base_wrist):.4f} ~ "
                  f"{max(float(w[2]) for w in env.base_wrist):.4f}")
            print(f"  base_wrist 与 origin 的 z 差（末步）: "
                  f"{float(env.base_wrist[-1][2]) - float(env.origin[2]):+.4f}")

        print("\n" + "=" * 78)
        print("TCP 解析式验证")
        print("=" * 78)
        robot = env.env.robot
        tcp_local_pos = getattr(robot, "_tcp_local_pos", None)
        tcp_local_quat = getattr(robot, "_tcp_local_quat", None)
        print(f"  _tcp_local_pos  = {None if tcp_local_pos is None else tcp_local_pos.cpu().numpy()}")
        print(f"  _tcp_local_quat = {None if tcp_local_quat is None else tcp_local_quat.cpu().numpy()}")
        print(f"  gripper.root_link = {robot.gripper.root_link!r}")

        obs, _ = env.env.reset(seed=777)
        arm_q = env.arm.get_qpos().flatten().clone()
        # 注意：Genesis 0.4.3 的 forward_kinematics 在 n_envs=1 时要求 (n_qs,)，
        # 传 (1, n_qs) 会触发 QuadrantsIndexError（见 _probe_fk_shape.py）
        eef_pos, eef_quat = env.arm.forward_kinematics(
            arm_q.reshape(-1).contiguous(), links_idx_local=[env.link.idx_local],
        )
        eef_pos = eef_pos.reshape(3)
        eef_quat = eef_quat.reshape(4)
        tcp_obs = obs["state"]["gripper"]["tcp_pos"].flatten()
        rot = quat_to_rotmat_wxyz_torch(eef_quat.reshape(1, 4))[0]
        tcp_pred = eef_pos + rot @ tcp_local_pos.reshape(3)
        print(f"  FK attachment pos = {np.round(eef_pos.cpu().numpy(), 5)}")
        print(f"  观测 tcp_pos       = {np.round(tcp_obs.cpu().numpy(), 5)}")
        print(f"  解析 tcp (eef+Rot·off) = {np.round(tcp_pred.cpu().numpy(), 5)}")
        print(f"  误差 = {float((tcp_pred - tcp_obs).norm()):.6f} m")
        print(f"  TCP 在 attachment 系下的偏移 = {np.round(tcp_local_pos.cpu().numpy(), 5)}")

        print("\n" + "=" * 78)
        print("采样失败时是否抛 RuntimeError（用 BASE_CLEARANCE=0.60 逼出失败）")
        print("=" * 78)
        original = layout.BASE_CLEARANCE
        try:
            layout.BASE_CLEARANCE = 0.60
            print(f"  已设置 layout.BASE_CLEARANCE = {layout.BASE_CLEARANCE}")
            try:
                env._forced_seed = 999
                env.reset()
                print("  reset 成功（未抛异常）")
                pos = np.stack([e.get_pos().cpu().numpy() for e in env.env.objects])
                d = np.linalg.norm(pos[:, :2], axis=1)
                print(f"  9 件物体到基座距离 = {np.round(d, 3)}  min={d.min():.3f}")
            except Exception as exc:  # noqa: BLE001
                print(f"  抛出异常：{type(exc).__name__}: {exc}")
        finally:
            layout.BASE_CLEARANCE = original
            print(f"  已还原 BASE_CLEARANCE = {layout.BASE_CLEARANCE}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
