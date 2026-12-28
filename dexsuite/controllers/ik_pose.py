"""Provide absolute end-effector IK control with selectable pose backends."""  # 中文释义：提供带可选位姿后端的绝对末端执行器 IK 控制

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

import math  # 数学函数库，用于 pi 常量等
from typing import Any  # Any 表示任意类型

import torch  # PyTorch 张量计算
from gymnasium import spaces  # Gymnasium 动作空间定义

from dexsuite.core.registry import register_controller  # 导入控制器注册装饰器
from dexsuite.utils.orientation_utils import rpy_to_quat_wxyz_torch  # 导入 RPY 欧拉角转 wxyz 四元数函数
from dexsuite.utils.space_utils import float_box  # 导入构造浮点 Box 空间的工具

from .base_controller import Controller  # 导入控制器基类
from .pose_backend import make_pose_backend  # 导入位姿后端工厂函数
from .validation import (  # 从校验模块导入各校验函数
    normalize_pose_backend,  # 规范化位姿后端名
    require_bool,  # 校验布尔选项
    require_choice,  # 校验枚举选项
    require_limit_gain,  # 校验配置限位增益
    require_nonnegative_float,  # 校验非负浮点
    require_positive_float,  # 校验正浮点
    require_positive_int,  # 校验正整数
)


@register_controller("ik_pose")  # 以名称 "ik_pose" 注册该控制器
class IKPoseController(Controller):
    """Control absolute end-effector pose targets using iterative IK."""  # 中文释义：使用迭代 IK 控制绝对末端执行器位姿目标

    def __init__(
        self,
        *,
        entity: Any,  # 要控制的 Genesis 实体
        model: Any,  # 与实体关联的机器人组件模型
        normalized: bool | None = True,  # 动作是否归一化
        ik_max_iters: int | None,  # 最大 IK 迭代次数
        ik_damping: float | None,  # IK 阻尼值
        ik_max_step: float | None,  # 每次 IK 求解的最大关节步长
        ik_init: str | None,  # IK 初始化的种子策略
        clip: bool | None = None,  # 求解前是否裁剪动作，默认为 None
        backend: str = "mink",  # 位姿后端名称或别名，默认 mink
        ik_dt: float = 0.05,  # IK 积分时间步长（秒），默认 0.05
        solver: str = "quadprog",  # QP 求解器名称，默认 quadprog
        frame_type: str = "body",  # 后端任务坐标系类型，默认 body
        position_cost: float | list[float] | tuple[float, ...] = 1.0,  # 位置任务代价，默认 1.0
        orientation_cost: float | list[float] | tuple[float, ...] = 5.0,  # 姿态任务代价，默认 5.0
        posture_cost: float | list[float] | tuple[float, ...] = 1e-3,  # 位形任务代价，默认 1e-3
        damping_cost: float | list[float] | tuple[float, ...] = 1e-3,  # 阻尼任务代价，默认 1e-3
        lm_damping: float | None = None,  # LM 阻尼覆盖值，默认 None
        qp_damping: float = 1e-6,  # QP 阻尼值，默认 1e-6
        configuration_limit_gain: float = 0.95,  # 配置限位增益，默认 0.95
        pos_tol: float = 1e-4,  # 位置收敛容差，默认 1e-4
        rot_tol: float = 1e-4,  # 旋转收敛容差，默认 1e-4
        **kw: Any,  # 转发给 Controller 的额外关键字参数
    ) -> None:
        """Initialize the object.

        Args:
        entity: Genesis entity to control.
        model: Robot component model associated with the entity.
        normalized: Whether actions are normalized.
        ik_max_iters: Maximum IK iterations.
        ik_damping: IK damping value.
        ik_max_step: Maximum joint step per IK solve.
        ik_init: Seed policy for IK initialization.
        clip: Whether to clip actions before solving. Defaults to None.
        backend: Pose backend name or alias. Defaults to "mink".
        ik_dt: IK integration time step in seconds. Defaults to 0.05.
        solver: QP solver name. Defaults to "quadprog".
        frame_type: Backend task frame type. Defaults to "body".
        position_cost: Backend position task cost. Defaults to 1.0.
        orientation_cost: Backend orientation task cost. Defaults to 5.0.
        posture_cost: Backend posture task cost. Defaults to 1e-3.
        damping_cost: Backend damping task cost. Defaults to 1e-3.
        lm_damping: Levenberg-Marquardt damping override. Defaults to None.
        qp_damping: QP damping value. Defaults to 1e-6.
        configuration_limit_gain: Configuration-limit gain in `(0, 1]`. Defaults to 0.95.
        pos_tol: Position tolerance for convergence. Defaults to 1e-4.
        rot_tol: Rotation tolerance for convergence. Defaults to 1e-4.
        kw: Additional keyword arguments forwarded to `Controller`.
        """  # 中文释义：初始化绝对 IK 位姿控制器；校验各配置项并构建所选后端
        super().__init__(entity=entity, model=model, **kw)  # 调用基类初始化

        controller_name = "ik_pose"  # 定义控制器名称常量用于报错
        if normalized is None:  # 若未提供 normalized
            raise ValueError("ik_pose: 'normalized' is required.")  # 报错：normalized 必填
        if ik_max_iters is None or ik_damping is None or ik_init is None:  # 若 IK 关键参数缺失
            raise ValueError(  # 报错：三个参数必填
                "ik_pose: 'ik_max_iters', 'ik_damping', and 'ik_init' are required.",  # 错误消息
            )

        ik_max_iters_value = require_positive_int(  # 校验最大迭代次数为正整数
            controller_name,  # 控制器名
            "ik_max_iters",  # 参数名
            ik_max_iters,  # 参数值
        )
        ik_damping_value = require_nonnegative_float(  # 校验 IK 阻尼为非负浮点
            controller_name,  # 控制器名
            "ik_damping",  # 参数名
            ik_damping,  # 参数值
        )
        ik_max_step_value = (  # 校验 IK 最大步长为正浮点或 None
            None  # 未提供时为 None
            if ik_max_step is None  # 判断是否未提供
            else require_positive_float(controller_name, "ik_max_step", ik_max_step)  # 否则校验为正浮点
        )
        ik_dt_value = require_positive_float(controller_name, "ik_dt", ik_dt)  # 校验 IK 时间步长为正浮点
        lm_damping_value = (  # 决定 LM 阻尼值：未显式提供时复用 IK 阻尼
            ik_damping_value  # 默认使用 IK 阻尼值
            if lm_damping is None  # 判断是否未显式提供
            else require_nonnegative_float(controller_name, "lm_damping", lm_damping)  # 否则校验为非负浮点
        )
        qp_damping_value = require_nonnegative_float(  # 校验 QP 阻尼为非负浮点
            controller_name,  # 控制器名
            "qp_damping",  # 参数名
            qp_damping,  # 参数值
        )
        configuration_limit_gain_value = require_limit_gain(  # 校验配置限位增益在 (0,1]
            controller_name,  # 控制器名
            configuration_limit_gain,  # 参数值
        )
        pos_tol_value = require_nonnegative_float(controller_name, "pos_tol", pos_tol)  # 校验位置容差非负
        rot_tol_value = require_nonnegative_float(controller_name, "rot_tol", rot_tol)  # 校验旋转容差非负

        self.normalized = require_bool(controller_name, "normalized", normalized)  # 校验并保存归一化标志
        self.ik_max_iters = ik_max_iters_value  # 保存最大 IK 迭代次数
        self.ik_damping = ik_damping_value  # 保存 IK 阻尼
        self.ik_max_step = ik_max_step_value  # 保存最大 IK 步长
        self.ik_init = require_choice(  # 校验 IK 初始化策略为 home 或 current
            controller_name,  # 控制器名
            "ik_init",  # 参数名
            str(ik_init),  # 参数值转字符串
            {"home", "current"},  # 允许的取值集合
        )
        self.clip = (  # 保存裁剪标志：未提供时默认 False
            False if clip is None else require_bool(controller_name, "clip", clip)  # 未提供则 False，否则校验布尔
        )
        self.backend = normalize_pose_backend(controller_name, backend)  # 规范化并保存后端名
        self.ik_dt = ik_dt_value  # 保存 IK 时间步长
        self._link = self._get_end_effector_link()  # 获取末端执行器连杆句柄

        self._backend = make_pose_backend(  # 构建所选位姿后端
            controller_name=controller_name,  # 传入控制器名
            backend=self.backend,  # 传入后端名
            entity=self.entity,  # 传入实体
            model=self.model,  # 传入模型
            dofs_idx=self.dofs_idx,  # 传入受控自由度索引
            n_envs=self.n_envs,  # 传入环境数量
            device=self.device,  # 传入设备
            home_q=self.home_q,  # 传入零位配置
            dt=self.ik_dt,  # 传入时间步长
            solver=solver,  # 传入 QP 求解器
            frame_type=frame_type,  # 传入坐标系类型
            position_cost=position_cost,  # 传入位置代价
            orientation_cost=orientation_cost,  # 传入姿态代价
            posture_cost=posture_cost,  # 传入位形代价
            damping_cost=damping_cost,  # 传入阻尼代价
            lm_damping=lm_damping_value,  # 传入 LM 阻尼
            qp_damping=qp_damping_value,  # 传入 QP 阻尼
            max_joint_step=self.ik_max_step,  # 传入最大关节步长
            configuration_limit_gain=configuration_limit_gain_value,  # 传入配置限位增益
            pos_tol=pos_tol_value,  # 传入位置容差
            rot_tol=rot_tol_value,  # 传入旋转容差
            ik_max_iters=self.ik_max_iters,  # 传入最大 IK 迭代次数
            ik_damping=self.ik_damping,  # 传入 IK 阻尼
            ik_max_step=self.ik_max_step,  # 传入最大 IK 步长
        )

    def post_build(self) -> None:
        """Build backend state after entity creation."""  # 中文释义：实体创建后构建后端状态
        super().post_build()  # 调用基类 post_build
        self._backend.build(end_link_name=self.model.end_link)  # 用末端连杆名构建后端

    def reset(self, env_idx: torch.Tensor | None = None) -> None:
        """Clear backend solver state on environment reset.

        Args:
            env_idx: Environment indices to reset or sample. Defaults to None.
        """  # 中文释义：环境重置时清空后端求解器状态
        self._backend.reset(env_idx=env_idx)  # 重置后端状态

    def set_home_position(self, env_idx: torch.Tensor | None = None) -> None:
        """Reset home state using state-only Genesis semantics when selected.

        Args:
            env_idx: Environment indices to reset or sample. Defaults to None.
        """  # 中文释义：选择 genesis_internal 后端时仅重置状态到零位
        if self.backend == "genesis_internal":  # 若使用 Genesis 内部后端
            self._set_home_position_state_only(env_idx=env_idx)  # 仅重置状态
            return  # 提前返回
        super().set_home_position(env_idx=env_idx)  # 否则调用基类完整重置

    def action_space(self) -> spaces.Box:
        """Return the controller action space."""  # 中文释义：返回控制器动作空间
        if self.normalized:  # 若为归一化动作
            return float_box(-1.0, 1.0, shape=(6,))  # 返回 6 维 [-1, 1] Box
        low = torch.tensor(  # 构造非归一化动作下界
            [-1.0, -1.0, -1.0, -math.pi, -math.pi, -math.pi],  # 位置 ±1 米、姿态 ±π 弧度
            dtype=torch.float32,  # float32 类型
        )
        return float_box(low, -low)  # 返回以 [low, -low] 为边界的 Box

    @torch.no_grad()
    def _apply_cmd(self, vec_2d: torch.Tensor) -> None:
        v = self._expect_2d(vec_2d, 6).contiguous()  # 校验动作并转为 6 维 2D 连续张量
        if self.clip and self.normalized:  # 若需要裁剪且为归一化动作
            v = v.clamp(-1.0, 1.0)  # 裁剪到 [-1, 1]

        pos = v[:, :3].contiguous()  # 取前 3 维作为位置分量
        rpy = v[:, 3:].contiguous()  # 取后 3 维作为 RPY 欧拉角分量

        if self.normalized:  # 若为归一化动作
            rpy = rpy * float(math.pi)  # 将归一化角度映射到 [-π, π]
        elif self.clip:  # 非归一化但需要裁剪
            pos = pos.clamp(-1.0, 1.0)  # 位置裁剪到 [-1, 1] 米
            rpy = rpy.clamp(-math.pi, math.pi)  # 角度裁剪到 [-π, π]

        quat = rpy_to_quat_wxyz_torch(rpy).contiguous()  # 将 RPY 欧拉角转为 wxyz 四元数

        q_current = self._full_qpos_template(v.shape[0]).contiguous()  # 取当前全自由度关节位置作为模板
        if self.ik_init == "home":  # 若 IK 初始化策略为 home
            q_seed = q_current.clone()  # 复制当前位形作为种子
            if self.home_q is None or self.home_q.numel() != self.dof:  # 若零位配置缺失或长度不符
                q_seed[:, self.dofs_idx] = 0.0  # 受控自由度置零作为种子
            else:  # 否则使用零位配置
                q_seed[:, self.dofs_idx] = self.home_q.to(self.device).expand(  # 把零位配置写入受控自由度
                    v.shape[0],  # 扩展到批量
                    -1,  # 保持列数
                )
        else:  # 若 IK 初始化策略为 current
            q_seed = q_current  # 直接使用当前位形作为种子

        q_cmd = self._backend.solve_targets(  # 调用后端求解任务空间目标
            q_init=q_seed,  # 传入初始位形
            pos_tgt=pos,  # 传入目标位置
            quat_tgt=quat,  # 传入目标四元数
            iterations=self.ik_max_iters,  # 传入最大迭代次数
            integration_dt=self.ik_dt,  # 传入积分步长
            posture_targets=q_seed,  # 传入位形目标
        )
        self._control_position(q_cmd)  # 下达求解出的关节位置指令
