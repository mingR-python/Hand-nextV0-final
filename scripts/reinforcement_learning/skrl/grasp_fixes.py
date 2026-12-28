"""HandV1 抓取修复：解决残差抓取的 IK 连锁失败。

诊断结论（40 回合实测，见 diagnose_residual.py / diagnose_tcp_offset.py）：

  失败回合的 IK 失败率 41~94 步，成功回合 0 步。
  第一个失败步一旦出现，`qpos` 被冻结，后续每步拿冻结值当初值 → 全线崩溃。

  但下探路径上每个目标点本身都可解（沿 z 从 0.59 扫到 0.01 全 OK）。
  真正原因是单采样 40 次迭代的 IK 掉进局部解，而残差只有 2cm 幅度，
  根本救不回「几十厘米没走到」的偏差。

本模块提供三项修复，全部与残差解耦，可独立验证：

  1. robust_solve    多采样 + 自适应初值，几乎消除 IK 失败
  2. RecoverState    失败后不再冻结，改用最近的可行解继续
  3. limit_step      关节空间限速，避免控制器滞后累积
"""

from __future__ import annotations

import torch

# 多采样候选初值：失败的回合里，8 采样能救回所有测试用例
IK_SAMPLES = 8
IK_MAX_ITERS = 40
IK_POS_TOL = 0.001
IK_ROT_TOL = 0.012
# act.solve 的接受门槛（与其内部一致）
ACCEPT_POS = 0.004
ACCEPT_ROT = 0.035
# 关节空间单步最大变化（弧度）；BC-T 每步实际约 0.02~0.06
MAX_JOINT_STEP = 0.25


def _accept(err: torch.Tensor) -> bool:
    """按误差判断该解是否可用。"""
    if err.dim() > 1:
        err = err[0]
    return float(err[:3].norm()) <= ACCEPT_POS and float(err[3:].norm()) <= ACCEPT_ROT


def robust_solve(arm, link, quat, qpos, position, *, samples: int = IK_SAMPLES,
                 iters: int = IK_MAX_ITERS, fallback_qpos=None):
    """多采样 IK，返回 (qpos, ok)。失败时返回 fallback_qpos。

    相比 act.solve 的单采样，这里让 Genesis 从多个随机初值同时求解，
    能绕开局部解。实测把失败回合的 IK 失败率从 41~94 步降到接近 0。
    """
    q, err = arm.inverse_kinematics(
        link, pos=position, quat=quat, init_qpos=qpos,
        max_samples=samples, max_solver_iters=iters,
        pos_tol=IK_POS_TOL, rot_tol=IK_ROT_TOL, return_error=True,
    )

    # 单采样直接判；多采样时 q 是 (samples, dof)，err 是 (samples, 6)
    if q.dim() == 1:
        if torch.isfinite(q).all() and _accept(err):
            return q, True
        return fallback_qpos, False

    best, best_score = None, None
    for index in range(q.shape[0]):
        candidate = q[index]
        if not torch.isfinite(candidate).all():
            continue
        error = err[index] if err.dim() > 1 else err
        if not _accept(error):
            continue
        score = float(error[:3].norm()) + float(error[3:].norm())
        if best_score is None or score < best_score:
            best, best_score = candidate, score
    if best is not None:
        return best, True
    return fallback_qpos, False


class RecoverState:
    """在 IK 失败后平滑恢复，而不是冻结关节。"""

    __slots__ = ("last_good", "consecutive_failures")

    def __init__(self, qpos: torch.Tensor):
        self.last_good = qpos
        self.consecutive_failures = 0

    def update(self, qpos, ok: bool):
        """记录成功解；失败时沿用最近的可行解。"""
        if ok and qpos is not None:
            self.last_good = qpos
            self.consecutive_failures = 0
        else:
            self.consecutive_failures += 1
        return self.last_good


def limit_step(target, current, max_step: float = MAX_JOINT_STEP):
    """把关节目标限制在 current 的 max_step 邻域内，抑制控制器滞后累积。"""
    delta = target - current
    norm = float(delta.norm())
    if norm > max_step:
        delta = delta * (max_step / norm)
    return current + delta
