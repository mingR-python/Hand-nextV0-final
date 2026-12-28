"""一次性排查脚本：摸清可达性分析需要的 API 与几何量。

目的（为什么写这个）：
  三条诊断问题（关节限位 / 采样净空 / 可达边界）都需要同一批底层量：
    · 机械臂实体的 dofs 数量、名称、关节限位
    · 动作空间与 arm.get_qpos() 的维度对应关系
    · 采样区 low/high/radius 的实际数值
    · home 位姿、TCP 定义
  先把这些打印出来，避免后面三个脚本各自猜 API 猜错。

本脚本不做统计，只做一次性打印，可反复运行。
"""

from __future__ import annotations

import numpy as np
import torch

from dexsuite.environments.single.sorting import layout
from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def main() -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)
    try:
        print("=" * 78)
        print("1. 动作空间 / 实体 dofs")
        print("=" * 78)
        print(f"  env.action_space.shape = {env.action_space.shape}")
        low = env.low.cpu().numpy()
        high = env.high.cpu().numpy()
        print(f"  action low[:8]  = {np.round(low[:8], 3)}")
        print(f"  action high[:8] = {np.round(high[:8], 3)}")

        arm = env.arm
        print(f"\n  arm entity  = {type(arm).__name__}")
        print(f"  arm.n_dofs  = {arm.n_dofs}")
        print(f"  arm.get_qpos().shape = {tuple(arm.get_qpos().shape)}")
        print(f"  arm.n_links = {arm.n_links}")
        jl, ju = arm.get_dofs_limit()
        jl = jl.flatten().cpu().numpy()
        ju = ju.flatten().cpu().numpy()
        print(f"  get_dofs_limit() lower = {np.round(jl, 4)}")
        print(f"  get_dofs_limit() upper = {np.round(ju, 4)}")
        print(f"  joint names = {[j.name for j in arm.joints]}")
        for j in arm.joints:
            print(f"    {j.name:<40} n_dofs={j.n_dofs:<3} type={j.type}")

        print(f"\n  action low  vs  joint lower (前 7 个是否为同一约束):")
        print(f"    action low[:7]  = {np.round(low[:7], 4)}")
        print(f"    joint  lower    = {np.round(jl[:7], 4)}")
        print(f"    action high[:7] = {np.round(high[:7], 4)}")
        print(f"    joint  upper    = {np.round(ju[:7], 4)}")

        print(f"\n  link = {env.link.name!r} (idx_local={env.link.idx_local})")
        print(f"  arm link 名称 = {[l.name for l in arm.links]}")
        print(f"  hand entity = {type(env.env.robot.hand_ent).__name__}"
              f" n_dofs={env.env.robot.hand_ent.n_dofs}")

        print("\n" + "=" * 78)
        print("2. 采样区与到基座的距离")
        print("=" * 78)
        print(f"  layout.BASE_CLEARANCE = {layout.BASE_CLEARANCE}")
        print(f"  layout.SPAWN_GAP      = {layout.SPAWN_GAP}")
        print(f"  TARGET_XY = {np.round(layout.TARGET_XY, 3).tolist()}")
        env._forced_seed = 12345
        env.reset()
        area = env.env.sampling_area
        print(f"  sampling_area.center = {tuple(round(float(v), 4) for v in area.center)}")
        print(f"  sampling_area.low    = {tuple(round(float(v), 4) for v in area.low)}")
        print(f"  sampling_area.high   = {tuple(round(float(v), 4) for v in area.high)}")
        print(f"  sampling_area.radius = {area.radius:.4f}")

        pos = np.stack([e.get_pos().cpu().numpy() for e in env.env.objects])
        base_xy = np.asarray(area.center, dtype=float)
        d = np.linalg.norm(pos[:, :2] - base_xy, axis=1)
        print(f"  本回合 9 件物体到基座距离 = {np.round(d, 3)}")
        print(f"  最小 {d.min():.3f}  中位 {np.median(d):.3f}  最大 {d.max():.3f}")
        print(f"  落在 <0.34m 的件数 = {int((d < 0.34).sum())}")

        print("\n" + "=" * 78)
        print("3. home 位姿与 TCP")
        print("=" * 78)
        obs, _ = env.env.reset(seed=12345)
        state = obs["state"]["manipulator"]
        print(f"  home eef_pos  = {np.round(state['eef_pos'].flatten().cpu().numpy(), 4)}")
        print(f"  home eef_quat = {np.round(state['eef_quat'].flatten().cpu().numpy(), 4)}")
        tcp = obs["state"]["gripper"]["tcp_pos"]
        print(f"  tcp_pos       = {np.round(tcp.flatten().cpu().numpy(), 4)}")
        print(f"  table_z       = {env.env.table_z:.4f}")
        print(f"  当前 qpos     = {np.round(arm.get_qpos().flatten().cpu().numpy(), 4)}")

        print("\n" + "=" * 78)
        print("4. IK 是否尊重关节限位（关键）")
        print("=" * 78)
        q_home = arm.get_qpos().flatten().clone()
        quat = state["eef_quat"].flatten().clone()
        # 故意给一个远超出工作空间的目标，看 IK 返回的 q 是否被限位内
        for r in (0.25, 0.35, 0.45):
            target = torch.tensor((r, 0.0, env.env.table_z), dtype=torch.float32)
            q, err = arm.inverse_kinematics(
                env.link, pos=target, quat=quat, init_qpos=q_home,
                max_samples=1, max_solver_iters=40,
                pos_tol=0.001, rot_tol=0.012, return_error=True,
            )
            qn = q.flatten().cpu().numpy()
            over = np.maximum(qn - ju[:7], 0.0)
            under = np.maximum(jl[:7] - qn, 0.0)
            print(f"  r={r:.2f}  err_pos={float(err[:3].norm()):.4f} "
                  f"err_rot={float(err[3:].norm()):.4f} "
                  f"超上限量={np.round(over, 4).tolist()} 超下限量={np.round(under, 4).tolist()}")

    finally:
        env.close()


if __name__ == "__main__":
    main()
