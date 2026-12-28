"""最小复现：forward_kinematics 的正确调用形状。

Genesis 0.4.3 的 forward_kinematics 对 qpos 形状敏感：
n_envs==0 时会自己加一维；n_envs>0 时需要 (n_envs, n_qs) 或 (n_qs,)。
本脚本把两种形状都试一遍，确定哪个能用，供 Q3 运动学扫描复用。
"""

from __future__ import annotations

import numpy as np

from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv


def main() -> None:
    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=True)
    try:
        arm, link = env.arm, env.link
        q = arm.get_qpos()
        print(f"q shape = {tuple(q.shape)}  n_envs = {env.env.n_envs}")
        for label, qq in (
            ("reshape(-1)", q.reshape(-1)),
            ("reshape(1,-1)", q.reshape(1, -1)),
            ("原件", q),
        ):
            try:
                pos, quat = arm.forward_kinematics(
                    qq.contiguous(), links_idx_local=[link.idx_local])
                print(f"  {label:<16} OK  pos={np.round(pos.reshape(-1).cpu().numpy(), 4)}"
                      f" quat={np.round(quat.reshape(-1).cpu().numpy(), 4)}")
            except Exception as exc:  # noqa: BLE001
                print(f"  {label:<16} 失败 {type(exc).__name__}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
