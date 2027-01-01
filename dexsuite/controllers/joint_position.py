"""Provide joint-space position control.

This controller commands target joint positions for a subset of the
entity's degrees of freedom (DoFs).

Two action conventions are supported:

1. Normalized (recommended for RL): actions are in [-1, 1] and mapped
   linearly into the joint limits read from the simulator.
2. Unnormalized (metric): actions are interpreted as absolute joint targets
   in each joint's native units (typically radians for revolute joints).
"""  # 中文释义：提供关节空间位置控制；支持归一化（[-1,1] 线性映射到关节限位）与非归一化（绝对关节目标）两种动作约定

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

import torch  # PyTorch 张量计算
from gymnasium import spaces  # Gymnasium 动作/观测空间定义

from dexsuite.core.registry import register_controller  # 导入控制器注册装饰器
from dexsuite.utils.space_utils import float_box  # 导入构造浮点 Box 空间的工具

from .base_controller import Controller  # 导入控制器基类


@register_controller("joint_position")  # 以名称 "joint_position" 注册该控制器
class JointPositionController(Controller):
    """Control robot joints with position commands.

    Action semantics:

    - If normalized is True:
      - Input action a is optionally clipped to [-1, 1] when clip is True.
      - The action is mapped per DoF linearly from [-1, 1] to the simulator
        limits [q_lo, q_hi].

    - If normalized is False:
      - The action is interpreted directly as absolute joint targets.
      - If clip is True and joint limits are available, targets are clamped to
        [q_lo, q_hi].

    Joint limits are fetched from the simulator in `post_build`, so
    non-normalized action spaces and normalized mapping require `post_build`
    before stepping.
    """  # 中文释义：用位置指令控制机器人关节；归一化动作线性映射到关节限位，非归一化动作直接作为绝对目标

    def __init__(
        self,
        *,
        entity: object,  # 要控制的仿真实体
        model: object,  # 对应的机器人组件模型
        normalized: bool | None,  # 动作是否在归一化范围 [-1, 1]
        clip: bool | None,  # 是否将动作裁剪到合法范围
        **kw: object,  # 传递给基类的额外关键字参数
    ) -> None:
        """Initialize the object.

        Args:
            entity: The simulation entity to control.
            model: The corresponding robot component model.
            normalized: Whether actions are in the normalized range [-1, 1].
            clip: Whether to clip actions to the valid range.
            kw: Additional keyword arguments for the base controller.

        Raises:
            ValueError: If required parameters are missing.
        """  # 中文释义：初始化关节位置控制器；缺少必需参数时抛 ValueError
        super().__init__(entity=entity, model=model, **kw)  # 调用基类初始化
        if normalized is None or clip is None:  # 若 normalized 或 clip 未提供
            raise ValueError("joint_position: 'normalized' and 'clip' are required.")  # 报错：两个参数必填
        self.normalized = bool(normalized)  # 保存归一化标志
        self.clip = bool(clip)  # 保存裁剪标志
        self._lo_1d: torch.Tensor | None = None  # 初始化关节下界（待 post_build 填充）
        self._hi_1d: torch.Tensor | None = None  # 初始化关节上界（待 post_build 填充）

    def post_build(self) -> None:
        """Fetch joint limits from the simulator.

        Genesis may report limits per environment ((n_envs, D)). This method
        reduces them to a single pair of 1D bound vectors (D,) using min and max
        across environments.
        """  # 中文释义：从仿真器读取关节限位并归约为 1D 边界
        super().post_build()  # 调用基类 post_build（安装运行时增益）
        lo, hi = self.entity.get_dofs_limit(dofs_idx_local=self.dofs_idx)  # 读取受控自由度的关节限位
        lo, hi = self._reduce_bounds_1d(lo, hi)  # 将批量边界归约为 1D
        self._lo_1d = lo.to(dtype=torch.float32, device=self.device).contiguous()  # 下界转 float32 并移到设备
        self._hi_1d = hi.to(dtype=torch.float32, device=self.device).contiguous()  # 上界转 float32 并移到设备

    def action_space(self) -> spaces.Box:
        """Return the controller's Gymnasium action space.

        Returns:
            A spaces.Box of shape (dof,).

            - If normalized is True, the space is always [-1, 1].
            - If normalized is False, the space bounds are the simulator joint
              limits. This requires post_build to have been called.

        Raises:
            RuntimeError: If limits are required but not initialized yet.
        """  # 中文释义：返回 Gymnasium 动作空间；归一化时为 [-1,1]，否则为关节限位
        if self.normalized:  # 若为归一化动作
            return float_box(-1.0, 1.0, shape=(self.dof,))  # 返回 [-1, 1] 的 Box
        if self._lo_1d is None or self._hi_1d is None:  # 非归一化但限位未初始化
            raise RuntimeError(  # 抛出运行时错误
                "joint_position.action_space (non-normalized) requires built limits. "  # 错误消息：需要已构建限位
                "Call env.reset() after ds.make() before querying action_space().",  # 提示调用顺序
            )
        return float_box(self._lo_1d, self._hi_1d)  # 返回以关节限位为边界的 Box

    @torch.no_grad()
    def _apply_cmd(self, vec_2d: torch.Tensor) -> None:
        """Apply a joint position command.

        Args:
            vec_2d: Action tensor with shape (D,) or (n_envs, D).

        Raises:
            RuntimeError: If normalized mapping is requested but limits are not
                initialized (missing post_build).
        """  # 中文释义：应用关节位置指令；归一化时线性映射，非归一化时按需裁剪
        a = self._expect_2d(vec_2d, self.dof).contiguous()  # 校验并转为 2D 连续张量
        if self.normalized:  # 若为归一化动作
            if self._lo_1d is None or self._hi_1d is None:  # 若限位未初始化
                raise RuntimeError(  # 抛出运行时错误
                    "joint_position: limits not initialized; call env.reset() first.",  # 错误消息：限位未初始化
                )
            a = a.clamp(-1.0, 1.0) if self.clip else a  # 需要裁剪则裁剪到 [-1, 1]
            tgt = (  # 将归一化动作线性映射到 [lo, hi]
                self._lo_1d + (a + 1.0) * 0.5 * (self._hi_1d - self._lo_1d)  # 线性映射公式
            ).contiguous()  # 确保内存连续
        else:  # 非归一化动作
            tgt = a  # 直接使用动作作为目标
            if self.clip and (self._lo_1d is not None) and (self._hi_1d is not None):  # 需要裁剪且限位可用
                tgt = torch.minimum(  # 上界裁剪
                    torch.maximum(tgt, self._lo_1d),  # 先取下界
                    self._hi_1d,  # 再取上界
                ).contiguous()  # 确保内存连续
        self._control_position(tgt)  # 下达位置控制指令
