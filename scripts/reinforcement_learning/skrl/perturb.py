"""环境扰动：让 BC-T 的弱点暴露出来，给残差 PPO 发挥空间。

═══════════════════════════════════════════════════════════════
为什么需要这个
═══════════════════════════════════════════════════════════════

BC-T 是**开环**的：`residual_grasp_env.reset()` 里一次性算出整条
`base_wrist` 轨迹，之后 125 步不再看物体位置。它对「执行过程中
世界发生变化」完全没有反应能力。

而那 8 个固定偏移探测失败、1080 组配对打平，说明**在标称环境下
BC-T 已经接近最优**，残差没空间。要体现 PPO 的用处，必须让环境
出现 BC-T 处理不了、但残差能处理的变化。

三条约束（缺一不可）：
  1. 打破 BC-T —— 必须利用它的开环弱点
  2. 可观测     —— 扰动后果必须出现在残差观测里
                   （qpos/qvel/eef_pos/物体位置/接触位）
  3. 在权限内   —— 造成的偏差必须 < 腕部残差上限 ±2cm

═══════════════════════════════════════════════════════════════
三种扰动
═══════════════════════════════════════════════════════════════

  · object_shift  执行中物体被水平推走 d 米（一次性）
  · action_noise  每步关节目标加高斯噪声 σ
  · action_delay  动作延迟 n 步执行（模拟控制延迟）

object_shift 最贴合已诊断的失败机制：实测失败回合物体被推开
40~380mm。这里把同一机制缩小到 1~2cm —— 残差够得着的尺度。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class PerturbConfig:
    """扰动配置。三项可独立开关。"""

    object_shift_m: float = 0.0  # 一次性水平位移幅度（米），0 表示关闭
    object_shift_step: int = 45  # 在第几步施加（默认接近段末尾，物体还可见）
    object_shift_angle: float = 0.0  # 位移方向（弧度），0 = +x
    action_noise: float = 0.0  # 关节目标高斯噪声标准差（弧度）
    action_delay: int = 0  # 动作延迟步数

    @property
    def enabled(self) -> bool:
        return (self.object_shift_m > 0 or self.action_noise > 0
                or self.action_delay > 0)

    def describe(self) -> str:
        parts = []
        if self.object_shift_m > 0:
            parts.append(f"物体位移 {self.object_shift_m*1000:.0f}mm@step{self.object_shift_step}")
        if self.action_noise > 0:
            parts.append(f"动作噪声 σ={self.action_noise:.4f}rad")
        if self.action_delay > 0:
            parts.append(f"动作延迟 {self.action_delay}步")
        return " + ".join(parts) if parts else "无扰动"


class Perturbation:
    """在残差环境上施加可控扰动。"""

    def __init__(self, config: PerturbConfig):
        self.config = config
        self._delay_buffer: deque | None = None
        self._shifted = False
        self.applied_shift_m = 0.0

    def reset(self) -> None:
        self._shifted = False
        self.applied_shift_m = 0.0
        if self.config.action_delay > 0:
            # 延迟缓冲：填满零残差，使前 n 步实际不生效
            self._delay_buffer = deque(maxlen=self.config.action_delay + 1)

    def on_step(self, env, step_idx: int) -> None:
        """在物理步进前调用：处理物体位移。"""
        cfg = self.config
        if cfg.object_shift_m <= 0 or self._shifted:
            return
        if step_idx != cfg.object_shift_step:
            return

        import genesis as gs
        entity = env.entity
        pos = entity.get_pos()
        if not torch.is_tensor(pos):
            pos = torch.as_tensor(pos, dtype=torch.float32, device=env.device)

        delta = np.array([
            np.cos(cfg.object_shift_angle),
            np.sin(cfg.object_shift_angle),
            0.0,
        ], dtype=np.float32) * cfg.object_shift_m

        try:
            entity.set_pos(pos + torch.as_tensor(delta, device=env.device))
            # 复位速度，避免位移被判成高速运动
            if hasattr(entity, "set_vel"):
                entity.set_vel(torch.zeros(3, device=env.device))
            if hasattr(entity, "set_ang"):
                entity.set_ang(torch.zeros(3, device=env.device))
            self.applied_shift_m = cfg.object_shift_m
        except Exception:
            # 位移失败不致命，只是这一步的扰动没生效
            pass
        self._shifted = True

    def on_action(self, delta: torch.Tensor) -> torch.Tensor:
        """在残差送入物理前调用：处理噪声与延迟。"""
        cfg = self.config
        if cfg.action_noise > 0:
            noise = torch.randn_like(delta) * cfg.action_noise
            delta = (delta + noise).clamp(-1.0, 1.0)
        if cfg.action_delay > 0 and self._delay_buffer is not None:
            self._delay_buffer.append(delta)
            if len(self._delay_buffer) > cfg.action_delay:
                return self._delay_buffer[0]
            return torch.zeros_like(delta)
        return delta
