"""Q3 交叉验证：运动学探测器的判定 vs Q1 实测回合结果。

═══════════════════════════════════════════════════════════════
为什么必须做这一步
═══════════════════════════════════════════════════════════════
`probe_workspace_boundary.py` 只回答「IK 能不能解出这个点」。
但 Q1 已实测：有些点 IK 解得出（err_ik < 1mm），机械臂却到不了 ——
因为 IK 换到了另一条臂构型（解支跳变 1~4 rad），控制器在 125 步内翻不过去。

所以「运动学可达」不等于「实测可达」。本脚本把两者对齐：

  对 Q1 的每个回合，取闭合阶段的真实命令点，跑一遍与 Q3 相同的运动学探测，
  再和该回合的实测结果（成功/失败）比对。

输出混淆矩阵：
  · 探测=不可达 & 实测=失败   → 探测器说得对（真阳性）
  · 探测=可达   & 实测=成功   → 探测器说得对（真阴性）
  · 探测=可达   & 实测=失败   → 探测器过于乐观（记下解支跳变）
  · 探测=不可达 & 实测=成功   → 探测器过于悲观

只有混淆矩阵说清「探测器的可达判据是哪个量」，
Q3 的边界数字才能写进结论。

用法：
  python -m scripts.reinforcement_learning.skrl.verify_probe_vs_episodes \
      --q1 outputs/rl/q1_reachability.json --episodes 45 \
      --output outputs/rl/q3_verify.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl import grasp_fixes as fix
from scripts.reinforcement_learning.skrl.probe_workspace_boundary import fk_pos, probe_point
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

CLOSE_IDX = [i for i, (p, _) in enumerate(act.SCHEDULE) if p == 2][-1]


def _close_phase_qpos(env) -> torch.Tensor:
    """跑到闭合阶段起点，返回当时的实际关节位置（= 生产路径用的 IK 初值）。

    生产方式：每个控制步都用 `arm.get_qpos()`（当前实际关节）当初值。
    这里复刻同一件事：reset 后用零残差（纯 BC-T）推进到闭合阶段开始，
    此时 `arm.get_qpos()` 就是生产路径在闭合首步会用的初值。

    为什么不直接用 home_q：一开始就是这么写的，结果 P2 判据一致率只有 17%。
    原因是 home 离近基座目标太远，IK 会收敛到另一条解支，
    测出来的解支跳变几乎是常数（中位 2.1 rad），完全没有区分度。
    """
    close_start = sum(act.PHASE_STEPS[:2])  # 42 + 30 = 72，闭合阶段首步
    while env.step_idx < close_start:
        _o, _r, term, trunc, _info = env.step(np.zeros(22, dtype=np.float32))
        if bool(term) or bool(trunc):
            break
    return env.arm.get_qpos().reshape(-1).clone()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=45)
    parser.add_argument("--base-seed", type=int, default=210000,
                        help="与 Q1 默认种子一致，便于逐回合对照")
    parser.add_argument("--reach-tol", type=float, default=0.02)
    parser.add_argument("--branch-tol", type=float, default=0.60,
                        help="解支跳变阈值（rad）：超过则认为控制器跟不上")
    parser.add_argument("--q1", type=Path, default=None,
                        help="若给出 Q1 的 JSON，用于对照同一批种子")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    # 先读 Q1 的实测结果，按 (seed, class_id) 索引
    truth: dict[tuple[int, int], dict] = {}
    if args.q1 and args.q1.exists():
        raw = json.loads(args.q1.read_text(encoding="utf-8"))
        for e in raw["episodes"]:
            truth[(int(e["seed"]), int(e["class_id"]))] = e
        print(f"已载入 Q1 实测结果 {len(truth)} 条（{args.q1}）")

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color", use_robust_ik=True)
    rows: list[dict] = []
    try:
        env._forced_seed = 500000
        env.reset()
        home_q = env.arm.get_qpos().reshape(-1).clone()
        quat = env.home_quat.reshape(4).clone()
        lower, upper = env.arm.get_dofs_limit()
        lower = lower.reshape(-1).cpu().numpy().astype(float)
        upper = upper.reshape(-1).cpu().numpy().astype(float)

        for index in range(args.episodes):
            seed = args.base_seed + index
            for class_id in range(3):
                key = (seed, class_id)
                if truth and key not in truth:
                    continue
                env.episode_count = class_id
                env._forced_seed = seed
                env.reset()
                # 本回合真实命令点（闭合末，无残差时即 base_wrist）
                cmd = env.base_wrist[CLOSE_IDX].reshape(-1).cpu().numpy().astype(float)
                # 与生产路径对齐的 IK 初值：闭合阶段实际关节位置。
                # 用 home_q 当初值会系统性地求出另一条解支，导致 P2 判据全部失效
                # （首版就是这么错的，一致率只有 17%）。
                close_q = _close_phase_qpos(env)
                probe = probe_point(env, cmd[:2], float(cmd[2]), quat, close_q, lower, upper)
                rec = {
                    "seed": seed, "class_id": class_id,
                    "cmd_radius": float(np.linalg.norm(cmd[:2])),
                    "probe_ok": probe["ok"],
                    "probe_err_fk": probe["err_fk"],
                    "probe_limit_margin": probe["limit_margin"],
                    "probe_branch_jump": probe["branch_jump"],
                }
                if key in truth:
                    t = truth[key]
                    rec["actual_success"] = bool(t["success"])
                    rec["actual_base_dist"] = float(t["base_dist"])
                    rec["actual_cmd_radius"] = float(t["command_radius"])
                    rec["actual_ctrl_err"] = float(t["close_mean_ctrl"])
                rows.append(rec)
    finally:
        env.close()

    judged = [r for r in rows if "actual_success" in r]

    print(f"\n{'='*100}")
    print(f"Q3 探测器 vs 实测（{len(rows)} 个回合的闭合命令点，其中 {len(judged)} 个有 Q1 实测对照）")
    print(f"{'='*100}")
    print(f"探测器的两种可达判据：")
    print(f"  P1 纯 IK      ：IK 成功 且 FK 误差 <= {args.reach_tol*1000:.0f}mm")
    print(f"  P2 IK+解支    ：P1 且 解支跳变 <= {args.branch_tol:.2f} rad")

    for name, key in (("P1 纯 IK", "p1"), ("P2 IK+解支", "p2")):
        for r in judged:
            r[key] = bool(r["probe_ok"] and r["probe_err_fk"] <= args.reach_tol
                          and (key == "p1" or r["probe_branch_jump"] <= args.branch_tol))

    if judged:
        for name, key in (("P1 纯 IK", "p1"), ("P2 IK+解支", "p2")):
            tp = sum(1 for r in judged if not r[key] and not r["actual_success"])
            tn = sum(1 for r in judged if r[key] and r["actual_success"])
            over = [r for r in judged if r[key] and not r["actual_success"]]
            under = [r for r in judged if not r[key] and r["actual_success"]]
            print(f"\n{'-'*100}")
            print(f"{name} 混淆矩阵")
            print(f"{'-'*100}")
            print(f"  {'':<22}{'实测成功':>12}{'实测失败':>12}")
            print(f"  {'探测=可达':<22}{tn:>12}{len(over):>12}")
            print(f"  {'探测=不可达':<22}{len(under):>12}{tp:>12}")
            acc = (tn + tp) / len(judged)
            print(f"  一致率 {acc:.0%}（{tn+tp}/{len(judged)}）")
            if over:
                print(f"  过于乐观的回合（探测可达但实测失败）{len(over)} 个：")
                print(f"    {'seed':>8}{'cls':>4}{'cmd半径':>10}{'解支跳变':>10}"
                      f"{'限位余量':>10}{'实测ctrl误差':>14}")
                for r in sorted(over, key=lambda x: -x["probe_branch_jump"])[:10]:
                    print(f"    {r['seed']:>8}{r['class_id']:>4}{r['cmd_radius']:>10.3f}"
                          f"{r['probe_branch_jump']:>10.2f}{r['probe_limit_margin']:>10.4f}"
                          f"{r['actual_ctrl_err']*1000:>13.1f}mm")

    # 按命令半径汇总探测结果（不看实测，纯几何结论）
    print(f"\n{'-'*100}")
    print(f"纯几何结论（只看探测器，全部 {len(rows)} 回合）")
    print(f"{'-'*100}")
    print(f"{'命令半径':>10}{'样本':>7}{'IK成功':>9}{'解支跳变中位':>14}{'解支>0.6':>10}")
    edges = (0.0, 0.22, 0.26, 0.28, 0.30, 0.34, 0.40, 1.0)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = [r for r in rows if lo <= r["cmd_radius"] < hi]
        if not sub:
            continue
        print(f"[{lo:.2f},{hi:.2f}){len(sub):>7}"
              f"{sum(r['probe_ok'] for r in sub):>9}"
              f"{np.median([r['probe_branch_jump'] for r in sub]):>14.2f}"
              f"{sum(1 for r in sub if r['probe_branch_jump'] > args.branch_tol):>10}")

    print(f"\n{'='*100}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "reach_tol": args.reach_tol, "branch_tol": args.branch_tol,
            "n": len(rows), "n_judged": len(judged), "rows": rows,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
