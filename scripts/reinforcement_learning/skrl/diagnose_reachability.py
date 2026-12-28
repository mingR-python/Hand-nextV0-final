"""Q1 诊断：近基座失败是「关节限位」还是「控制器跟踪」问题。

═══════════════════════════════════════════════════════════════
为什么这么拆
═══════════════════════════════════════════════════════════════

已有结论把近基座失败归因为「机械臂走不到目标」。但「走不到」有三种完全不同的
成因，修法完全不同：

  A. 关节限位卡住
     IK 想要 -3.2 rad，joint4 上限只有 -0.0698 rad → 目标根本不可实现。
     修法：改采样区 / 改抓取姿态。
  B. 控制器跟踪不上
     IK 给出的关节解合法且远未触限位，但 PD 控制器一步只走一部分，
     目标每步都在变，误差逐累积 → 实际关节始终落后。
     修法：限速 / 加步数 / 改控制增益。
  C. IK 本身解不出来
     多采样也找不到满足 4mm 的解 → robust_solve 回退到 last_good，
     机械臂停在原地。
     修法：改 IK 初值策略。

本脚本用一条误差分解把三者分开。定义（都在 attachment 连杆位置上比较）：

  err_ik    = | FK(q_ik)      - wrist_target |    IK 解与命令位姿的差
  err_ctrl  = | FK(q_actual)  - FK(q_ik)     |    控制器跟踪残差
  err_total = | FK(q_actual)  - wrist_target |    端到端

  · err_ik 大       → A 或 C（限位或 IK 失败）
  · err_ctrl 大     → B（跟踪问题）
  · 两者都小        → 这一回合本来就没问题

判 A 还是 C 看两条：
  · IK 解是否顶在限位上（margin = min(q - lower, upper - q)，单位 rad）
  · robust_solve 是否回退（ok=False）

实现方式：monkeypatch `grasp_fixes.robust_solve` 截获 IK 输出，
不改源文件、不复制 step 逻辑，保证走的是真实代码路径。

用法：
  python -m scripts.reinforcement_learning.skrl.diagnose_reachability \
      --scenes 20 --output outputs/rl/q1_reachability.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts import train_sorting_act as act
from scripts.reinforcement_learning.skrl import grasp_fixes as fix
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv

PHASE_STEPS = (42, 30, 19, 24, 10)  # 与 grasp_expert.PHASE_STEPS 同步
PHASE_END = tuple(np.cumsum(PHASE_STEPS).tolist())  # (42, 72, 91, 115, 125)
CLOSE_PHASE = 2  # 闭合阶段：目标腕位静止，抓取成败在这里决定
BAD_ZONE_M = 0.34  # 「近基座危险区」上界（来自前序 120 次抓取的拐点）


def phase_of(step_idx: int) -> int:
    """把步号映射到阶段编号。"""
    for index, end in enumerate(PHASE_END):
        if step_idx < end:
            return index
    return len(PHASE_END) - 1


def fk_pos(arm, link, qpos: torch.Tensor) -> np.ndarray:
    """正运动学：关节角 → attachment 连杆世界位置。

    注意 Genesis 0.4.3 在 n_envs=1 时必须传 (n_qs,) 形状，传 (1, n_qs) 会
    抛 QuadrantsIndexError（见 _probe_fk_shape.py 的最小复现）。
    """
    pos, _quat = arm.forward_kinematics(
        torch.as_tensor(qpos).reshape(-1).contiguous(), links_idx_local=[link.idx_local],
    )
    return pos.reshape(-1).detach().cpu().numpy().astype(float)


class Interceptor:
    """截获 robust_solve 的输入输出，不改源文件。"""

    def __init__(self) -> None:
        self.records: list[dict] = []
        self._original = None

    def install(self) -> None:
        self._original = fix.robust_solve
        interceptor = self

        def wrapper(arm, link, quat, qpos, position, **kwargs):
            out_qpos, ok = interceptor._original(
                arm, link, quat, qpos, position, **kwargs)
            interceptor.records.append({
                # 命令目标（attachment 连杆世界位置）
                "target": np.asarray(
                    position.detach().cpu().numpy(), dtype=float).reshape(-1).tolist(),
                # IK 返回的关节解；失败时是 fallback（= last_good）
                "q_ik": None if out_qpos is None else
                        out_qpos.reshape(-1).detach().cpu().numpy().astype(float).tolist(),
                # IK 求解前的实际关节（作为初值）
                "q_init": qpos.reshape(-1).detach().cpu().numpy().astype(float).tolist(),
                "ok": bool(ok),
                # fallback 时 out_qpos 就是 last_good，与 q_init 可能不同
                "fallback": not bool(ok),
            })
            return out_qpos, ok

        fix.robust_solve = wrapper

    def restore(self) -> None:
        if self._original is not None:
            fix.robust_solve = self._original
            self._original = None


def run_episode(env, seed: int, class_id: int, icept: Interceptor) -> dict | None:
    """跑一个完整抓取回合，记录闭合阶段的误差分解。"""
    env.episode_count = class_id
    env._forced_seed = seed
    icept.records.clear()
    # 注意：ResidualGraspEnv.ik_failures 在 reset() 里不归零，是跨回合累计值，
    # 直接读会得到「从环境构造到现在」的总数。这里记下起点，只统计本回合增量。
    ik_before = env.ik_failures
    env.reset()

    obj_xy = env.entity.get_pos().cpu().numpy()[:2].copy()
    base_dist = float(np.linalg.norm(obj_xy))
    lower, upper = env.arm.get_dofs_limit()
    lower = lower.reshape(-1).cpu().numpy().astype(float)
    upper = upper.reshape(-1).cpu().numpy().astype(float)

    close_steps: list[dict] = []
    done, info = False, {}
    while not done:
        step_idx = env.step_idx
        records_before = len(icept.records)
        _o, _r, term, trunc, info = env.step(np.zeros(22, dtype=np.float32))
        done = bool(term) or bool(trunc)

        # 本步的 IK 记录（step() 内部刚调用过一次 robust_solve）
        new = icept.records[records_before:]
        if not new:
            continue
        rec = new[-1]

        q_actual = env.arm.get_qpos().reshape(-1).cpu().numpy().astype(float)
        q_ik = np.asarray(rec["q_ik"], dtype=float) if rec["q_ik"] is not None else None
        target = np.asarray(rec["target"], dtype=float)

        # 误差分解（attachment 连杆位置）
        p_actual = fk_pos(env.arm, env.link, env.arm.get_qpos())
        p_ik = fk_pos(env.arm, env.link, torch.as_tensor(q_ik)) if q_ik is not None else None
        err_ik = float(np.linalg.norm(p_ik - target)) if p_ik is not None else float("nan")
        err_ctrl = (float(np.linalg.norm(p_actual - p_ik))
                    if p_ik is not None else float("nan"))
        err_total = float(np.linalg.norm(p_actual - target))

        # 调解限位余量：正数=还在范围内，负数=已越界
        ref = q_ik if q_ik is not None else q_actual
        margins = np.minimum(ref - lower, upper - ref)
        tcp = env._last_obs["state"]["gripper"]["tcp_pos"].reshape(-1).cpu().numpy().astype(float)
        obj = env.entity.get_pos().cpu().numpy().astype(float)

        # 关节空间跳变：IK 解相对当前实际关节的距离。
        # 这不是误差，是「同一位姿的另一个解支」的度量：
        # 若 |q_ik - q_actual| 接近 π 的整数倍，说明 IK 换到了另一条臂构型，
        # 控制器必须让整条臂翻转才能跟上 —— 一步之内不可能。
        q_jump = float(np.linalg.norm(q_actual - q_ik)) if q_ik is not None else float("nan")
        j1_jump = float(abs(((q_actual[0] - q_ik[0] + np.pi) % (2 * np.pi)) - np.pi)) \
            if q_ik is not None else float("nan")

        row = {
            "step_idx": int(step_idx),
            "phase": int(phase_of(step_idx)),
            "ok": bool(rec["ok"]),
            "target": target.tolist(),
            "q_ik": None if q_ik is None else q_ik.tolist(),
            "q_actual": q_actual.tolist(),
            "err_ik": err_ik,
            "err_ctrl": err_ctrl,
            "err_total": err_total,
            "q_jump": q_jump,
            "j1_jump": j1_jump,
            "min_limit_margin": float(margins.min()),
            "min_margin_joint": int(np.argmin(margins)),
            "tcp": tcp.tolist(),
            "obj": obj.tolist(),
            "tcp_obj_dist": float(np.linalg.norm(tcp - obj)),
            "tcp_obj_dist_xy": float(np.linalg.norm(tcp[:2] - obj[:2])),
            "target_to_obj": float(np.linalg.norm(target[:2] - obj[:2])),
        }
        if row["phase"] == CLOSE_PHASE:
            close_steps.append(row)

    if not close_steps:
        return None

    last = close_steps[-1]
    # 整个闭合阶段里控制器跟踪误差 / IK 误差的累计
    ctrl = np.array([r["err_ctrl"] for r in close_steps])
    ikerr = np.array([r["err_ik"] for r in close_steps])
    jump = np.array([r["q_jump"] for r in close_steps])
    j1jump = np.array([r["j1_jump"] for r in close_steps])
    return {
        "seed": seed,
        "class_id": class_id,
        "success": bool(info.get("success")),
        "base_dist": base_dist,
        # 命令点（attachment）到基座的水平距离 —— 与物体半径不同，见 _probe_tcp_frame
        "command_radius": float(np.linalg.norm(last["target"][:2])),
        "ik_failures": int(env.ik_failures - ik_before),
        "close_n": len(close_steps),
        "close_last": last,
        "close_max_ctrl": float(np.nanmax(ctrl)),
        "close_max_ik": float(np.nanmax(ikerr)),
        "close_mean_ctrl": float(np.nanmean(ctrl)),
        "close_mean_ik": float(np.nanmean(ikerr)),
        "close_max_jump": float(np.nanmax(jump)),
        "close_max_j1jump": float(np.nanmax(j1jump)),
        "close_min_margin": float(min(r["min_limit_margin"] for r in close_steps)),
        "close_any_fail": bool(any(not r["ok"] for r in close_steps)),
        "joint_lower": lower.tolist(),
        "joint_upper": upper.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=210000)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--detail-n", type=int, default=5,
                        help="打印几个近基座回合的逐关节明细")
    args = parser.parse_args()

    env = ResidualGraspEnv(device="cpu", task="sorting_shape_color",
                           frame_stack=4, use_robust_ik=True)
    icept = Interceptor()
    icept.install()
    rows: list[dict] = []
    started = time.time()
    try:
        for index in range(args.scenes):
            seed = args.base_seed + index
            for class_id in range(3):
                out = run_episode(env, seed, class_id, icept)
                if out:
                    rows.append(out)
    finally:
        icept.restore()
        env.close()
    elapsed = time.time() - started

    n = len(rows)
    ok = sum(r["success"] for r in rows)

    print(f"\n{'='*96}")
    print(f"Q1 误差分解（{n} 次抓取，成功 {ok}/{n} = {ok/n:.0%}，耗时 {elapsed:.0f}s）")
    print(f"{'='*96}")

    # ── 总览：成功 vs 失败 ────────────────────────────────────
    print(f"\n闭合阶段误差分解（attachment 连杆位置，单位 mm）")
    print(f"{'-'*96}")
    print(f"{'':<14}{'样本':>6}{'err_ik':>10}{'err_ctrl':>10}{'err_total':>11}"
          f"{'最小限位余量':>14}{'TCP-物体':>11}")
    print(f"{'-'*96}")
    for label, subset in (("成功", [r for r in rows if r["success"]]),
                          ("失败", [r for r in rows if not r["success"]]),
                          ("全部", rows)):
        if not subset:
            continue
        print(f"{label:<14}{len(subset):>6}"
              f"{np.mean([r['close_mean_ik'] for r in subset])*1000:>10.1f}"
              f"{np.mean([r['close_mean_ctrl'] for r in subset])*1000:>10.1f}"
              f"{np.mean([r['close_last']['err_total'] for r in subset])*1000:>11.1f}"
              f"{np.mean([r['close_min_margin'] for r in subset]):>14.3f}"
              f"{np.mean([r['close_last']['tcp_obj_dist_xy'] for r in subset])*1000:>11.1f}")

    # ── 按基座距离分档 ────────────────────────────────────────
    edges = (0.0, 0.28, 0.34, 0.40, 0.46, 1.0)
    print(f"\n{'-'*96}")
    print(f"按「目标到基座距离」分档（复核前序 120 次抓取的结论）")
    print(f"{'距离区间':<14}{'样本':>6}{'成功率':>9}{'IK失败回合':>12}{'err_ik':>10}"
          f"{'err_ctrl':>10}{'min余量':>11}{'TCP-物体XY':>12}")
    print(f"{'-'*96}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = [r for r in rows if lo <= r["base_dist"] < hi]
        if not sub:
            continue
        k = sum(r["success"] for r in sub)
        fail_ep = sum(1 for r in sub if r["close_any_fail"])
        print(f"[{lo:.2f},{hi:.2f}){'':<4}{len(sub):>6}{k/len(sub):>8.0%}{fail_ep:>12}"
              f"{np.mean([r['close_mean_ik'] for r in sub])*1000:>10.1f}"
              f"{np.mean([r['close_mean_ctrl'] for r in sub])*1000:>10.1f}"
              f"{np.mean([r['close_min_margin'] for r in sub]):>11.3f}"
              f"{np.mean([r['close_last']['tcp_obj_dist_xy'] for r in sub])*1000:>12.1f}")

    # ── 按「命令点半径」分档（真正的可达性变量）────────────────
    print(f"\n{'-'*96}")
    print(f"按「命令点（attachment）到基座水平距离」分档 ← 这才是可达性变量")
    print(f"{'命令点半径':<14}{'样本':>6}{'成功率':>9}{'err_ctrl':>10}{'q跳变':>9}"
          f"{'j1跳变':>9}{'min余量':>10}")
    print(f"{'-'*96}")
    edges2 = (0.0, 0.22, 0.26, 0.30, 0.34, 0.40, 1.0)
    for lo, hi in zip(edges2[:-1], edges2[1:]):
        sub = [r for r in rows if lo <= r["command_radius"] < hi]
        if not sub:
            continue
        k = sum(r["success"] for r in sub)
        print(f"[{lo:.2f},{hi:.2f}){'':<4}{len(sub):>6}{k/len(sub):>8.0%}"
              f"{np.mean([r['close_mean_ctrl'] for r in sub])*1000:>10.1f}"
              f"{np.median([r['close_max_jump'] for r in sub]):>9.2f}"
              f"{np.median([r['close_max_j1jump'] for r in sub]):>9.2f}"
              f"{np.mean([r['close_min_margin'] for r in sub]):>10.3f}")

    # ── 三个假设的判定 ────────────────────────────────────────
    fail = [r for r in rows if not r["success"]]
    near = [r for r in rows if r["base_dist"] < BAD_ZONE_M]
    print(f"\n{'='*96}")
    print("假设判定")
    print(f"{'='*96}")
    if fail:
        print(f"  A 关节限位：失败回合闭合期最小限位余量 中位 "
              f"{np.median([r['close_min_margin'] for r in fail]):+.4f} rad")
        at_limit = sum(1 for r in fail if r["close_min_margin"] < 0.01)
        print(f"     余量 < 0.01 rad（实质顶在限位上）的失败回合：{at_limit}/{len(fail)}")
        print(f"     IK 解超出限位的回合：{sum(1 for r in fail if r['close_min_margin'] < 0)}"
              f"/{len(fail)}")
    if near:
        print(f"  B 控制器跟踪：近基座(<{BAD_ZONE_M}m) 失败回合 close_mean_ctrl 中位 "
              f"{np.median([r['close_mean_ctrl'] for r in near])*1000:.1f} mm")
        print(f"     近基座回合 close_mean_ik 中位 "
              f"{np.median([r['close_mean_ik'] for r in near])*1000:.1f} mm")
        nf = [r for r in near if not r["success"]]
        if nf:
            print(f"     其中失败回合 close_mean_ctrl 中位 "
                  f"{np.median([r['close_mean_ctrl'] for r in nf])*1000:.1f} mm，"
                  f"close_mean_ik 中位 {np.median([r['close_mean_ik'] for r in nf])*1000:.1f} mm")
    total_ik_fail = sum(r["ik_failures"] for r in rows)
    print(f"  C IK 失败：全样本累计 ik_failures = {total_ik_fail}"
          f"（平均 {total_ik_fail/max(n,1):.1f} 次/回合）")
    print(f"    闭合期出现 ok=False 的回合：{sum(1 for r in rows if r['close_any_fail'])}/{n}")

    # ── 解支跳变判定（跟踪问题的真实机制）────────────────────
    if fail:
        print(f"\n  解支跳变：失败回合 close_max_jump 中位 "
              f"{np.median([r['close_max_jump'] for r in fail]):.2f} rad，"
              f"close_max_j1jump 中位 {np.median([r['close_max_j1jump'] for r in fail]):.2f} rad")
        if ok:
            good = [r for r in rows if r["success"]]
            print(f"            成功回合 close_max_jump 中位 "
                  f"{np.median([r['close_max_jump'] for r in good]):.2f} rad，"
                  f"close_max_j1jump 中位 {np.median([r['close_max_j1jump'] for r in good]):.2f} rad")
        big = sum(1 for r in fail if r["close_max_j1jump"] > np.pi / 2)
        print(f"            j1 跳变 > π/2（换臂构型）的失败回合：{big}/{len(fail)}")

    # ── 逐关节明细：近基座失败回合 ────────────────────────────
    detail = [r for r in rows if r["base_dist"] < BAD_ZONE_M and not r["success"]]
    detail = detail[:args.detail_n]
    if detail:
        print(f"\n{'='*96}")
        print(f"逐关节明细（{len(detail)} 个「近基座 + 失败」回合，闭合末步）")
        print(f"{'='*96}")
        lower = np.asarray(detail[0]["joint_lower"])
        upper = np.asarray(detail[0]["joint_upper"])
        for r in detail:
            last = r["close_last"]
            q_ik = last["q_ik"]
            q_ac = np.asarray(last["q_actual"])
            print(f"\n  seed={r['seed']} class={r['class_id']} "
                  f"base_dist={r['base_dist']:.3f}m  IK失败步={r['ik_failures']}")
            print(f"    命令位姿  = {np.round(np.asarray(last['target']), 4)}")
            print(f"    TCP       = {np.round(np.asarray(last['tcp']), 4)}")
            print(f"    物体      = {np.round(np.asarray(last['obj']), 4)}")
            print(f"    err_ik={last['err_ik']*1000:.1f}mm  "
                  f"err_ctrl={last['err_ctrl']*1000:.1f}mm  "
                  f"err_total={last['err_total']*1000:.1f}mm")
            print(f"    {'关节':<6}{'q_ik':>10}{'q_actual':>11}{'差':>10}"
                  f"{'下限':>10}{'上限':>10}{'余量':>10}{'占量程':>9}")
            for j in range(len(lower)):
                qi = float("nan") if q_ik is None else q_ik[j]
                qa = q_ac[j]
                margin = min(qa - lower[j], upper[j] - qa)
                span = upper[j] - lower[j]
                frac = (qa - lower[j]) / span if span > 1e-9 else 0.0
                print(f"    j{j+1:<5}{qi:>10.4f}{qa:>11.4f}{qa-qi:>10.4f}"
                      f"{lower[j]:>10.3f}{upper[j]:>10.3f}{margin:>10.4f}{frac:>8.0%}")

    print(f"\n{'='*96}\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n": n, "success": ok, "rate": ok / n, "elapsed_s": elapsed,
            "close_phase": CLOSE_PHASE,
            "joint_lower": rows[0]["joint_lower"] if rows else [],
            "joint_upper": rows[0]["joint_upper"] if rows else [],
            "episodes": [{k: v for k, v in r.items() if k != "close_last"} for r in rows],
            "close_last": [
                {"seed": r["seed"], "class_id": r["class_id"],
                 "success": r["success"], "base_dist": r["base_dist"], **r["close_last"]}
                for r in rows
            ],
        }
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                               encoding="utf-8")
        print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
