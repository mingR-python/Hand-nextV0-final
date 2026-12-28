"""Q3：用纯运动学扫出机械臂的真实可达边界（不依赖物体随机落点）。

═══════════════════════════════════════════════════════════════
为什么必须用运动学而不是「跑策略统计」
═══════════════════════════════════════════════════════════════
前面的结论都是「物体落在哪里 → 成功率」，这只覆盖物体恰好去过的地方，
分不清「不可达」与「可达但控制器跟不上」。纯运动学扫描给出与采样无关的
**可达真值集合**，是判断「该不该改采样区」的唯一硬证据。

═══════════════════════════════════════════════════════════════
探测什么
═══════════════════════════════════════════════════════════════
对每个极坐标目标 (r, θ)：
  1. 把目标换算成 BC-T 会真正命令的那个点（attachment 连杆位置）
  2. 用与 `grasp_fixes.robust_solve` 完全相同的参数求 IK
  3. 用 FK 回算到达位置，量误差

判定分三档（必须分开，否则会把「控制器跟不上」误记成「不可达」）：
  · reachable_OK    : IK 成功（err_ik <= ACCEPT_POS/ROT）
  · joint_clearance : IK 解的限位余量；接近 0 说明是限位在卡
  · branch_jump     : |q_ik - q_home| 很大 → 需要整臂换构型，控制器一步跟不上

═══════════════════════════════════════════════════════════════
坐标系约定（由 _probe_tcp_frame.py 实测确定，勿改）
═══════════════════════════════════════════════════════════════
  BC-T 命令的是 attachment 连杆位置，闭合时相对物体中心有**固定世界方向**偏移
  （-58.0, -34.1) mm（std < 0.05mm，40 回合验证），z 由 origin 与预测决定。
  命令姿态恒为 home_quat（无残差时）。

  因此本脚本扫描的是**命令点**的极坐标，同时回报它对应的物体位置
  （= 命令点 - 偏移），便于与采样分布对比。

用法：
  python -m scripts.reinforcement_learning.skrl.probe_workspace_boundary \
      --radii 0.18:0.60:0.02 --angles 16 --output outputs/rl/q3_workspace.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from dexsuite.utils.orientation_utils import quat_to_rotmat_wxyz_torch
from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl import grasp_fixes as fix
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

# BC-T 闭合命令相对物体中心的固定世界坐标偏移（实测，见模块文档）
BC_OFFSET_XY = (-0.0580, -0.0341)


def fk_pos(arm, link, qpos: torch.Tensor) -> np.ndarray:
    """正运动学 → attachment 连杆世界位置（Genesis 0.4.3 要求 (n_qs,) 形状）。"""
    pos, _ = arm.forward_kinematics(
        torch.as_tensor(qpos).reshape(-1).contiguous(), links_idx_local=[link.idx_local])
    return pos.reshape(-1).detach().cpu().numpy().astype(float)


def probe_point(env, cmd_xy: np.ndarray, cmd_z: float,
                quat: torch.Tensor, home_q: torch.Tensor,
                lower: np.ndarray, upper: np.ndarray) -> dict:
    """对一个命令点做 IK + FK，返回三档判定。"""
    target = torch.tensor((float(cmd_xy[0]), float(cmd_xy[1]), float(cmd_z)),
                          dtype=torch.float32)
    # 与生产路径完全一致的求解参数
    q, err = env.arm.inverse_kinematics(
        env.link, pos=target, quat=quat, init_qpos=home_q,
        max_samples=fix.IK_SAMPLES, max_solver_iters=fix.IK_MAX_ITERS,
        pos_tol=fix.IK_POS_TOL, rot_tol=fix.IK_ROT_TOL, return_error=True,
    )
    q = q.reshape(-1)
    err = err.reshape(-1)
    ok = (torch.isfinite(q).all()
          and float(err[:3].norm()) <= fix.ACCEPT_POS
          and float(err[3:].norm()) <= fix.ACCEPT_ROT)
    qn = q.detach().cpu().numpy().astype(float)
    p_fk = fk_pos(env.arm, env.link, q)
    err_fk = float(np.linalg.norm(p_fk - target.detach().cpu().numpy().astype(float)))
    margin = float(np.min(np.minimum(qn - lower, upper - qn)))
    jump = float(np.linalg.norm(qn - home_q.detach().cpu().numpy().astype(float)))
    return {
        "ok": bool(ok),
        "err_ik_pos": float(err[:3].norm()),
        "err_ik_rot": float(err[3:].norm()),
        "err_fk": err_fk,
        "limit_margin": margin,
        "branch_jump": jump,
        "q": qn.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radii", default="0.16:0.60:0.02",
                        help="起始:结束:步长（命令点到基座水平距离）")
    parser.add_argument("--angles", type=int, default=16)
    parser.add_argument("--reach-tol", type=float, default=0.02,
                        help="判定「真的到达」的位置误差阈值（米）")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    lo, hi, step = (float(v) for v in args.radii.split(":"))
    radii = np.arange(lo, hi + 1e-9, step)
    angles = np.linspace(-np.pi, np.pi, args.angles, endpoint=False)

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=True)
    grid = np.zeros((len(radii), len(angles)), dtype=object)
    rows: list[dict] = []
    started = time.time()
    try:
        # 基准状态：用 home 关节做 IK 初值、home 姿态做命令姿态
        env._forced_seed = 500000
        env.reset()
        home_q = env.arm.get_qpos().reshape(-1).clone()
        quat = env.home_quat.reshape(4).clone()
        lower, upper = env.arm.get_dofs_limit()
        lower = lower.reshape(-1).cpu().numpy().astype(float)
        upper = upper.reshape(-1).cpu().numpy().astype(float)
        # 命令点 z：闭合末的实际值（= 物体中心高度 + 固定偏移）
        cmd_z = float(env.base_wrist[-1][2])

        print(f"\n搜索命令点极坐标：r∈[{lo:.2f},{hi:.2f}]/{len(radii)} 档，"
              f"θ 取 {len(angles)} 个方向，共 {len(radii)*len(angles)} 点")
        print(f"命令 z = {cmd_z:.4f}m  姿态 = home（恒定）  IK 参数 = "
              f"samples={fix.IK_SAMPLES} iters={fix.IK_MAX_ITERS} "
              f"pos_tol={fix.IK_POS_TOL} rot_tol={fix.IK_ROT_TOL}", flush=True)

        for ri, r in enumerate(radii):
            for ai, th in enumerate(angles):
                cmd_xy = np.array((r * math.cos(th), r * math.sin(th)))
                out = probe_point(env, cmd_xy, cmd_z, quat, home_q, lower, upper)
                obj_xy = cmd_xy - np.asarray(BC_OFFSET_XY)
                reaches = out["ok"] and out["err_fk"] <= args.reach_tol
                out.update({
                    "r": float(r), "theta_deg": float(math.degrees(th)),
                    "command_xy": cmd_xy.tolist(),
                    "object_xy": obj_xy.tolist(),
                    "object_r": float(np.linalg.norm(obj_xy)),
                    "reaches": bool(reaches),
                })
                rows.append(out)
                grid[ri, ai] = out
            if ri % 4 == 0:
                print(f"  r={r:.2f}m 完成", flush=True)
    finally:
        env.close()
    elapsed = time.time() - started

    # ── 极坐标矩阵：✓ 真到达 / o IK成功但FK偏 / . 不可达 ───────
    print(f"\n{'='*104}")
    print(f"Q3 可达性矩阵（{len(rows)} 点，耗时 {elapsed:.0f}s）")
    print(f"  ✓ = IK 成功且 FK 到达 <={args.reach_tol*1000:.0f}mm"
          f"   o = IK 报成功但 FK 偏 >{args.reach_tol*1000:.0f}mm   . = IK 失败")
    print(f"{'='*104}")
    header = "  r\\θ  " + "".join(f"{math.degrees(t):>5.0f}" for t in angles)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for ri, r in enumerate(radii):
        cells = []
        for ai in range(len(angles)):
            o = grid[ri, ai]
            cells.append("    ✓" if o["reaches"] else ("    o" if o["ok"] else "    ."))
        print(f"  {r:.2f} " + "".join(cells))

    # ── 按半径汇总 ────────────────────────────────────────────
    print(f"\n{'-'*104}")
    print(f"{'命令半径':>10}{'物体半径':>10}{'真到达':>9}{'IK成功':>9}"
          f"{'最小限位余量':>14}{'最小臂跳变':>12}")
    print(f"{'-'*104}")
    per_radius = []
    for ri, r in enumerate(radii):
        sub = [rows[ri * len(angles) + ai] for ai in range(len(angles))]
        reaches = sum(o["reaches"] for o in sub)
        ik_ok = sum(o["ok"] for o in sub)
        obj_r = float(np.mean([o["object_r"] for o in sub]))
        margin = min(o["limit_margin"] for o in sub)
        jump = min(o["branch_jump"] for o in sub)
        per_radius.append({"r": float(r), "object_r": obj_r,
                           "reaches": reaches, "ik_ok": ik_ok,
                           "n": len(sub), "min_margin": margin, "min_jump": jump})
        print(f"{r:>10.2f}{obj_r:>10.2f}{reaches:>6}/{len(sub):<3}"
              f"{ik_ok:>6}/{len(sub):<3}{margin:>14.4f}{jump:>12.2f}")

    # ── 由内向外找连续可达环的边界 ────────────────────────────
    full_rings = [p for p in per_radius if p["reaches"] == p["n"]]
    any_rings = [p for p in per_radius if p["reaches"] > 0]
    print(f"\n{'='*104}")
    print("边界结论")
    print(f"{'='*104}")
    if full_rings:
        print(f"  整环完全可达的命令点半径："
              f"{min(p['r'] for p in full_rings):.2f} – {max(p['r'] for p in full_rings):.2f} m")
        print(f"  对应物体中心半径：{min(p['object_r'] for p in full_rings):.3f} – "
              f"{max(p['object_r'] for p in full_rings):.3f} m")
    if any_rings:
        print(f"  至少部分可达的命令点半径："
              f"{min(p['r'] for p in any_rings):.2f} – {max(p['r'] for p in any_rings):.2f} m")
    # 内边界：从最小半径开始，第一个「整环可达」的半径
    inner = next((p["r"] for p in per_radius if p["reaches"] == p["n"]), None)
    inner_obj = next((p["object_r"] for p in per_radius if p["reaches"] == p["n"]), None)
    outer = None
    outer_obj = None
    for p in reversed(per_radius):
        if p["reaches"] == p["n"]:
            outer, outer_obj = p["r"], p["object_r"]
            break
    print(f"  内边界（命令点 / 物体）= "
          f"{'N/A' if inner is None else f'{inner:.2f} / {inner_obj:.2f}'} m")
    print(f"  外边界（命令点 / 物体）= "
          f"{'N/A' if outer is None else f'{outer:.2f} / {outer_obj:.2f}'} m")
    print(f"{'='*104}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "radii": radii.tolist(),
            "angles_deg": [float(math.degrees(t)) for t in angles],
            "cmd_z": cmd_z,
            "reach_tol": args.reach_tol,
            "bc_offset_xy": list(BC_OFFSET_XY),
            "ik_params": {"samples": fix.IK_SAMPLES, "iters": fix.IK_MAX_ITERS,
                          "pos_tol": fix.IK_POS_TOL, "rot_tol": fix.IK_ROT_TOL},
            "per_radius": per_radius,
            "boundary": {"inner_cmd": inner, "inner_obj": inner_obj,
                         "outer_cmd": outer, "outer_obj": outer_obj},
            "points": rows,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
