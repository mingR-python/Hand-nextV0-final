"""Provide joint-space torque and force control.

This controller commands direct joint torques and forces for a subset of the
entity's degrees of freedom (DoFs).

Two action conventions are supported:

1. Normalized: actions are in [-1, 1] and scaled by tau_max.
2. Unnormalized: actions are interpreted directly as torques/forces in the
   simulator's native units (typically N·m for revolute joints).
"""  # 中文释义：提供关节空间力矩/力控制；归一化动作按 tau_max 缩放，非归一化动作直接作为力矩/力

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

import math  # 数学函数库，用于 isfinite 判断

import torch  # PyTorch 张量计算
from gymnasium import spaces  # Gymnasium 动作空间定义

from dexsuite.core.registry import register_controller  # 导入控制器注册装饰器
from dexsuite.utils.space_utils import float_box  # 导入构造浮点 Box 空间的工具

from .base_controller import Controller  # 导入控制器基类


@register_controller("joint_torque")  # 以名称 "joint_torque" 注册该控制器
class JointTorqueController(Controller):  # 关节力矩/力控制器
    """Control robot joints with torque or force commands.

    Action semantics:

    - If normalized is True:
      - Input action a is optionally clipped to [-1, 1] when clip is True.
      - The commanded torque is the (possibly clipped) action scaled by tau_max.

    - If normalized is False:
      - The action is interpreted directly as the commanded torque or force.
      - When clip is True and simulator limits are available, torques are
        clamped to those limits.

    `tau_max` is required for both modes to keep configuration consistent and
    to provide bounded action spaces when normalized. When `normalized` is
    false, the action space is taken from simulator limits fetched in `post_build`.
    """  # 中文释义：用力矩/力指令控制关节；归一化动作乘 tau_max，非归一化动作直接作为力矩并可按限位裁剪

    def __init__(  # 初始化关节力矩控制器
        self,  # 控制器实例自身
        *,  # 其后的参数必须用关键字传入
        entity: object,  # 要控制的仿真实体
        model: object,  # 对应的机器人组件模型
        normalized: bool | None,  # 动作是否在归一化范围 [-1, 1]
        clip: bool | None,  # 是否将动作裁剪到合法范围
        tau_max: float | None,  # 归一化动作对应的最大力矩（normalized=True 时使用）
        **kw: object,  # 传递给基类的额外关键字参数
    ) -> None:  # 构造函数无返回值
        """Initialize the object.

        Args:
            entity: The simulation entity to control.
            model: The corresponding robot component model.
            normalized: Whether actions are in the normalized range [-1, 1].
            clip: Whether to clip actions to the valid range.
            tau_max: The maximum torque for normalized actions.
            kw: Additional keyword arguments for the base controller.

        Raises:
            ValueError: If required parameters are missing or invalid.
        """  # 中文释义：初始化关节力矩控制器；缺少或非法参数时抛 ValueError
        super().__init__(entity=entity, model=model, **kw)  # 调用基类初始化
        if normalized is None or clip is None or tau_max is None:  # 若 normalized、clip 或 tau_max 未提供
            raise ValueError(  # 报错：三个参数必填
                "joint_torque: 'normalized', 'clip', and 'tau_max' are required.",  # 错误消息
            )  # 结束 ValueError 构造
        if not (  # 校验 tau_max 必须为正有限数
            isinstance(tau_max, int | float)  # 须为整数或浮点数
            and math.isfinite(float(tau_max))  # 须为有限值
            and tau_max > 0.0  # 须大于 0
        ):  # 结束 tau_max 合法性判断
            raise ValueError(f"joint_torque: tau_max must be > 0, got {tau_max!r}.")  # 报错：tau_max 须为正
        self.normalized = bool(normalized)  # 保存归一化标志
        self.clip = bool(clip)  # 保存裁剪标志
        self.tau_max = float(tau_max)  # 保存最大力矩值

        self._lo_tau: torch.Tensor | None = None  # 初始化力矩下界（待 post_build 填充）
        self._hi_tau: torch.Tensor | None = None  # 初始化力矩上界（待 post_build 填充）

    def post_build(self) -> None:  # 场景构建后读取力矩/力限位
        """Fetch torque/force limits from the simulator.

        Genesis may report per-environment limits with shape (n_envs, D). This
        method reduces them to 1D bounds (D,) using min and max across
        environments.
        """  # 中文释义：从仿真器读取力矩/力限位并归约为 1D 边界
        super().post_build()  # 调用基类 post_build（安装运行时增益）
        lo, hi = self.entity.get_dofs_force_range(dofs_idx_local=self.dofs_idx)  # 读取受控自由度的力限位
        lo, hi = self._reduce_bounds_1d(lo, hi)  # 将批量边界归约为 1D
        self._lo_tau = lo.to(dtype=torch.float32, device=self.device).contiguous()  # 下界转 float32 并移到设备
        self._hi_tau = hi.to(dtype=torch.float32, device=self.device).contiguous()  # 上界转 float32 并移到设备

    def action_space(self) -> spaces.Box:  # 返回 Gymnasium 动作空间
        """Return the controller's Gymnasium action space.

        Returns:
            A spaces.Box of shape (dof,).

            - If normalized is True, the space is always [-1, 1].
            - If normalized is False, the space bounds are the simulator
              torque and force limits. This requires post_build to have been
              called.

        Raises:
            RuntimeError: If limits are required but not initialized yet.
        """  # 中文释义：返回 Gymnasium 动作空间；归一化时为 [-1,1]，否则为力矩/力限位
        if self.normalized:  # 若为归一化动作
            return float_box(-1.0, 1.0, shape=(self.dof,))  # 返回 [-1, 1] 的 Box
        if self._lo_tau is None or self._hi_tau is None:  # 非归一化但限位未初始化
            raise RuntimeError(  # 抛出运行时错误
                "joint_torque.action_space (non-normalized) requires built limits. "  # 错误消息：需要已构建限位
                "Call env.reset() after ds.make() before querying action_space().",  # 提示调用顺序
            )  # 结束 RuntimeError 构造
        return float_box(self._lo_tau, self._hi_tau)  # 返回以力矩限位为边界的 Box

    @torch.no_grad()  # 关闭梯度计算
    def _apply_cmd(self, vec_2d: torch.Tensor) -> None:  # 应用力矩/力指令
        """Apply a joint torque/force command.

        Args:
            vec_2d: Action tensor with shape (D,) or (n_envs, D).

        Raises:
            RuntimeError: If non-normalized clipping requires limits but limits
                are not initialized (missing post_build).
        """  # 中文释义：应用关节力矩/力指令；归一化时乘 tau_max，非归一化时按需裁剪
        a = self._expect_2d(vec_2d, self.dof).contiguous()  # 校验并转为 2D 连续张量
        if self.normalized:  # 若为归一化动作
            tau = (a.clamp(-1.0, 1.0) if self.clip else a) * self.tau_max  # 裁剪到 [-1,1] 后按 tau_max 缩放
        else:  # 非归一化动作
            if self._lo_tau is None or self._hi_tau is None:  # 若限位未初始化
                raise RuntimeError(  # 抛出运行时错误
                    "joint_torque: limits not initialized; call env.reset() first.",  # 错误消息：限位未初始化
                )  # 结束 RuntimeError 构造
            tau = (  # 需要裁剪则裁剪到力限位，否则直接使用动作
                torch.minimum(torch.maximum(a, self._lo_tau), self._hi_tau)  # 先取下界再取上界
                if self.clip  # 仅当需要裁剪时执行
                else a  # 否则直接用动作
            )  # 结束非归一化力矩计算
        self._control_force(tau.contiguous())  # 下达力矩/力控制指令
