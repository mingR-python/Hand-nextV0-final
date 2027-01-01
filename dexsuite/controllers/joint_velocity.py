"""Provide joint-space velocity control.

This controller commands target joint velocities for a subset of the
entity's degrees of freedom (DoFs).

Two action conventions are supported:

1. Normalized: actions are in [-1, 1] and scaled by v_max.
2. Unnormalized: actions are interpreted directly as velocities in each
   joint's native units per second (typically rad/s for revolute joints).
"""  # 中文释义：提供关节空间速度控制；归一化动作按 v_max 缩放，非归一化动作直接作为速度

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

import math  # 数学函数库，用于 isfinite 判断

import torch  # PyTorch 张量计算
from gymnasium import spaces  # Gymnasium 动作空间定义

from dexsuite.core.registry import register_controller  # 导入控制器注册装饰器
from dexsuite.utils.space_utils import float_box  # 导入构造浮点 Box 空间的工具

from .base_controller import Controller  # 导入控制器基类


@register_controller("joint_velocity")  # 以名称 "joint_velocity" 注册该控制器
class JointVelocityController(Controller):  # 关节速度控制器
    """Control robot joints with velocity commands.

    Action semantics:

    - If normalized is True:
      - Input action a is optionally clipped to [-1, 1] when clip is True.
      - The commanded velocity is the (possibly clipped) action scaled by v_max.

    - If normalized is False:
      - The action is interpreted directly as a velocity target.
      - When clip is True, velocities are clamped to [-v_max, v_max].

    `v_max` is required for both modes to keep the action space bounded and
    predictable.
    """  # 中文释义：用速度指令控制关节；归一化动作乘 v_max，非归一化动作直接作为速度并可按 ±v_max 裁剪

    def __init__(  # 初始化关节速度控制器
        self,  # 控制器实例自身
        *,  # 其后的参数必须用关键字传入
        entity: object,  # 要控制的仿真实体
        model: object,  # 对应的机器人组件模型
        normalized: bool | None,  # 动作是否在归一化范围 [-1, 1]
        clip: bool | None,  # 是否将动作裁剪到合法范围
        v_max: float | None,  # 归一化动作对应的最大速度
        **kw: object,  # 传递给基类的额外关键字参数
    ) -> None:  # 构造函数无返回值
        """Initialize the object.

        Args:
            entity: The simulation entity to control.
            model: The corresponding robot component model.
            normalized: Whether actions are in the normalized range [-1, 1].
            clip: Whether to clip actions to the valid range.
            v_max: The maximum velocity for normalized actions.
            kw: Additional keyword arguments for the base controller.

        Raises:
            ValueError: If required parameters are missing or invalid.
        """  # 中文释义：初始化关节速度控制器；缺少或非法参数时抛 ValueError
        super().__init__(entity=entity, model=model, **kw)  # 调用基类初始化
        if normalized is None or clip is None or v_max is None:  # 若 normalized、clip 或 v_max 未提供
            raise ValueError(  # 报错：三个参数必填
                "joint_velocity: 'normalized', 'clip', and 'v_max' are required.",  # 错误消息
            )  # 结束 ValueError 构造
        if not (  # 校验 v_max 必须为正有限数
            isinstance(v_max, int | float)  # 须为整数或浮点数
            and math.isfinite(float(v_max))  # 须为有限值
            and v_max > 0.0  # 须大于 0
        ):  # 结束 v_max 合法性判断
            raise ValueError(f"joint_velocity: v_max must be > 0, got {v_max!r}.")  # 报错：v_max 须为正
        self.normalized = bool(normalized)  # 保存归一化标志
        self.clip = bool(clip)  # 保存裁剪标志
        self.v_max = float(v_max)  # 保存最大速度值

    def action_space(self) -> spaces.Box:  # 返回 Gymnasium 动作空间
        """Return the controller's Gymnasium action space.

        Returns:
            A spaces.Box of shape (dof,).

            - If normalized is True, the space is always [-1, 1].
            - If normalized is False, the space is [-v_max, v_max] in
              joint velocity units.
        """  # 中文释义：返回 Gymnasium 动作空间；归一化时为 [-1,1]，否则为 [-v_max, v_max]
        if self.normalized:  # 若为归一化动作
            return float_box(-1.0, 1.0, shape=(self.dof,))  # 返回 [-1, 1] 的 Box
        return float_box(-self.v_max, self.v_max, shape=(self.dof,))  # 返回 [-v_max, v_max] 的 Box

    @torch.no_grad()  # 关闭梯度计算
    def _apply_cmd(self, vec_2d: torch.Tensor) -> None:  # 应用速度指令
        """Apply a joint velocity command.

        Args:
            vec_2d: Action tensor with shape (D,) or (n_envs, D).
        """  # 中文释义：应用关节速度指令；归一化时乘 v_max，非归一化时按 ±v_max 裁剪
        a = self._expect_2d(vec_2d, self.dof).contiguous()  # 校验并转为 2D 连续张量
        if self.normalized:  # 若为归一化动作
            v = (a.clamp(-1.0, 1.0) if self.clip else a) * self.v_max  # 裁剪到 [-1,1] 后按 v_max 缩放
        else:  # 非归一化动作
            v = a.clamp(-self.v_max, self.v_max) if self.clip else a  # 需要裁剪则裁剪到 ±v_max，否则直接用动作
        self._control_velocity(v.contiguous())  # 下达速度控制指令
