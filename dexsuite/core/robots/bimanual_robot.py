# 模块说明：由两个单臂机器人定义双臂机器人封装。
"""Define a bimanual robot wrapper from two single-arm robots."""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from typing import Any  # 导入 Any 类型，用于观测字典值注解

import genesis as gs  # 导入 Genesis 仿真引擎并简写为 gs
import torch  # 导入 PyTorch 张量库
from gymnasium import spaces  # 导入 Gymnasium 动作/观测空间定义

from dexsuite.core.robots.factory import make_arm_from_options  # 导入由选项构建单臂机器人的工厂函数
from dexsuite.options import ArmOptions, PoseOptions  # 导入机械臂与位姿选项类
from dexsuite.utils.action_utils import build_bimanual_layout, dispatch  # 导入双臂动作布局构建与动作分发工具


class BimanualRobot:  # 双臂机器人封装：由左右两个单臂机器人组成
    # 说明：动作按先左臂后右臂展平；观测分别以 left/right 键返回以保留臂归属。
    # 属性 left/right 为左右单臂机器人封装；layout 为两臂共享的展平动作布局。
    """Represent a bimanual robot composed of left and right arms.

    Actions are flattened with left-arm controls first, then right-arm controls. Observations are returned under separate `left` and `right` keys to preserve arm ownership.

    Attributes:
        left: Left single-arm robot wrapper.
        right: Right single-arm robot wrapper.
        layout: Flat action layout shared by both arms.
    """

    def __init__(  # 构造方法
        self,  # 实例自身
        *,  # 后续参数须以关键字传递
        arm_options: tuple[ArmOptions, ArmOptions],  # 左右臂选项对象对
        scene: gs.Scene,  # 添加两臂的 Genesis 场景
        pose_options: tuple[PoseOptions, PoseOptions],  # 左右基座位姿选项对
        visualize_tcp: bool = False,  # 是否可视化工具中心点（默认否）
    ):
        # 说明：初始化双臂机器人。
        """Initialize the object.

        Args:
        arm_options: Pair of left and right arm option objects.
        scene: Genesis scene to which both robots are added.
        pose_options: Pair of left and right base pose option objects.
        visualize_tcp: Whether to visualize tool center points. Defaults to False.
        """
        self.left = make_arm_from_options(  # 由选项构建左臂机器人并保存
            arm_options=arm_options[0],  # 左臂机械臂选项
            scene=scene,  # 场景
            pose_options=pose_options[0],  # 左臂基座位姿选项
            visualize_tcp=visualize_tcp,  # TCP 可视化开关
        )
        self.right = make_arm_from_options(  # 由选项构建右臂机器人并保存
            arm_options=arm_options[1],  # 右臂机械臂选项
            scene=scene,  # 场景
            pose_options=pose_options[1],  # 右臂基座位姿选项
            visualize_tcp=visualize_tcp,  # TCP 可视化开关
        )

    @property  # 属性装饰器
    def action_space(self) -> spaces.Box:  # 返回机器人展平的 Gymnasium 动作空间
        """Get the robot's flat Gymnasium action space."""  # 说明：获取展平动作空间
        return self._layout.as_box()  # 返回动作布局对应的 Box 空间

    def apply_action(self, action) -> None:  # 校验并分发展平动作张量到双臂
        # 说明：参数 action 为待校验或分发的动作张量。
        """Validate and dispatch a flat action tensor to both arms.

        Args:
            action: Action tensor to validate or dispatch.
        """
        if not torch.is_tensor(action):  # 若动作不是张量
            raise TypeError("action must be a torch.Tensor")  # 报类型错误
        if action.dtype != torch.float32:  # 若动作类型不是 float32
            raise TypeError("action dtype must be float32")  # 报类型错误

        if action.ndim == 1:  # 若为一维动作
            if action.numel() != self._act_dim:  # 若元素数与动作维度不符
                raise ValueError(  # 报数值错误
                    f"Expected ({self._act_dim},), got {tuple(action.shape)}",  # 期望与实际形状
                )
        elif action.ndim == 2:  # 若为二维动作（批处理）
            if action.shape[1] != self._act_dim:  # 若第二维与动作维度不符
                raise ValueError(  # 报数值错误
                    f"Expected (_, {self._act_dim}), got {tuple(action.shape)}",  # 期望与实际形状
                )
        else:  # 其他维度
            raise ValueError("Action must be 1D or 2D.")  # 报维度错误
        dispatch(self._layout, action)  # 通过动作布局将动作分发到双臂控制器

    def apply_action_validated(self, action: torch.Tensor) -> None:  # 直接应用动作（跳过形状/类型校验）
        # 说明：用于已在环境边界完成展平动作校验的热路径。
        """Apply an action without re-validating shape/dtype.

                Intended for hot paths that already validated the flat action at the
                environment boundary.

        Args:
            action: Action tensor to validate or dispatch.
        """
        dispatch(self._layout, action)  # 直接分发动作

    def install_pd(self) -> None:  # 初始化左右臂的 PD 控制器
        """Initialize the PD controllers for both the left and right arms."""  # 说明：初始化双臂 PD 控制器
        self.left.install_pd()  # 初始化左臂 PD 控制器
        self.right.install_pd()  # 初始化右臂 PD 控制器
        left_arm = self.left.arm_ctrl  # 取左臂控制器
        left_grip = getattr(self.left, "hand_ctrl", None)  # 取左臂夹爪控制器（可能不存在）
        right_arm = self.right.arm_ctrl  # 取右臂控制器
        right_grip = getattr(self.right, "hand_ctrl", None)  # 取右臂夹爪控制器（可能不存在）
        self._layout = build_bimanual_layout(  # 构建双臂动作布局并保存
            left_arm=left_arm,  # 左臂控制器
            left_grip=left_grip,  # 左夹爪控制器
            right_arm=right_arm,  # 右臂控制器
            right_grip=right_grip,  # 右夹爪控制器
        )

        self._act_dim = self._layout.total_dim  # 记录展平动作总维度

    def reset(self, env_idx=None) -> None:  # 将左右臂复位到初始位置
        # 说明：参数 env_idx 为要复位的环境下标（可选，None 表示全部复位）。
        """Reset both the left and right arms to their home positions.

        Args:
            env_idx: Optional indices of environments to reset. If None, resets all.
        """
        self.left.reset(env_idx=env_idx)  # 复位左臂
        self.right.reset(env_idx=env_idx)  # 复位右臂

    def get_obs(self) -> dict[str, Any]:  # 获取双臂合并观测
        # 说明：返回包含 'left' 与 'right' 两臂观测的字典。
        """Retrieve the combined observations from both arms.

        Returns:
            A dictionary containing the observations for the 'left' and 'right'
            arms.
        """
        return {"left": self.left.get_obs(), "right": self.right.get_obs()}  # 返回左右臂观测字典
