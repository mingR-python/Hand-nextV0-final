"""Provide operational-space pose control with selectable pose backends.

This controller keeps the public ``osc_pose`` action semantics:

    [dx, dy, dz, droll, dpitch, dyaw]

but internally uses Mink to solve a sequence of differential IK substeps toward
an end-effector pose reference. This makes ``osc_pose`` the production task-space
controller while preserving the same external API used by policies and teleop.
"""  # 中文释义：提供带可选后端的操作空间位姿控制；对外动作语义为 [dx,dy,dz,droll,dpitch,dyaw]，内部用 Mink 解一系列微分 IK 子步逼近末端位姿参考

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

from typing import Any  # Any 表示任意类型

import torch  # PyTorch 张量计算
from gymnasium import spaces  # Gymnasium 动作空间定义

from dexsuite.core.registry import register_controller  # 导入控制器注册装饰器
from dexsuite.utils.orientation_utils import (  # 从方向工具导入四元数运算
    quat_mul_wxyz_torch,  # 四元数乘法
    quat_normalize_torch,  # 四元数归一化
    rpy_to_quat_wxyz_torch,  # RPY 欧拉角转 wxyz 四元数
)
from dexsuite.utils.space_utils import float_box  # 导入构造浮点 Box 空间的工具

from .base_controller import Controller  # 导入控制器基类
from .pose_backend import make_pose_backend  # 导入位姿后端工厂函数
from .validation import (  # 从校验模块导入各校验函数
    normalize_pose_backend,  # 规范化位姿后端名
    require_bool,  # 校验布尔选项
    require_limit_gain,  # 校验配置限位增益
    require_nonnegative_float,  # 校验非负浮点
    require_optional_positive_float,  # 校验可选正浮点
    require_optional_positive_int,  # 校验可选正整数
    require_positive_float,  # 校验正浮点
    require_positive_int,  # 校验正整数
)


@register_controller("osc_pose")  # 以名称 "osc_pose" 注册该控制器
class OSCPoseController(Controller):
    """Control relative end-effector pose deltas using differential IK."""  # 中文释义：使用微分 IK 控制末端执行器的相对位姿增量

    def __init__(
        self,
        *,
        entity: Any,  # 要控制的 Genesis 实体
        model: Any,  # 与实体关联的机器人组件模型
        normalized: bool | None,  # 动作是否归一化
        clip: bool | None,  # 求解前是否裁剪动作
        lin_scale: float | None,  # 线位移动作尺度（米）
        ang_scale: float | None,  # 角位移动作尺度（弧度）
        mink_dt: float | None = 0.05,  # Mink 控制时间步长（秒），默认 0.05
        mink_substeps: int | None = 8,  # 微分 IK 子步数，默认 8
        solver: str | None = "quadprog",  # QP 求解器名称，默认 quadprog
        frame_type: str | None = "body",  # 后端任务坐标系类型，默认 body
        lin_speed_limit: float | None = 0.20,  # 线速度上限（米/秒），默认 0.20
        ang_speed_limit: float | None = 1.00,  # 角速度上限（弧度/秒），默认 1.00
        lin_accel_limit: float | None = 4.0,  # 线加速度上限，默认 4.0
        ang_accel_limit: float | None = 8.0,  # 角加速度上限，默认 8.0
        hard_stop_on_zero: bool = True,  # 零动作时是否硬停止速度参考，默认 True
        backend: str = "mink",  # 位姿后端名称或别名，默认 mink
        ik_max_iters: int | None = None,  # 后端所需的最大 IK 迭代次数，默认 None
        ik_damping: float | None = None,  # 后端所需的 IK 阻尼，默认 None
        position_cost: float | list[float] | tuple[float, ...] = 1.0,  # 位置任务代价，默认 1.0
        orientation_cost: float | list[float] | tuple[float, ...] = 5.0,  # 姿态任务代价，默认 5.0
        posture_cost: float | list[float] | tuple[float, ...] = 1e-3,  # 位形任务代价，默认 1e-3
        damping_cost: float | list[float] | tuple[float, ...] = 1e-3,  # 阻尼任务代价，默认 1e-3
        lm_damping: float = 1.0,  # LM 阻尼值，默认 1.0
        qp_damping: float = 1e-6,  # QP 阻尼值，默认 1e-6
        max_joint_step: float | None = 0.05,  # 每次求解最大关节步长，默认 0.05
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
        clip: Whether to clip actions before solving.
        lin_scale: Linear action scale in meters.
        ang_scale: Angular action scale in radians.
        mink_dt: Mink control time step in seconds. Defaults to 0.05.
        mink_substeps: Number of differential IK substeps. Defaults to 8.
        solver: QP solver name. Defaults to "quadprog".
        frame_type: Backend task frame type. Defaults to "body".
        lin_speed_limit: Linear speed limit in meters per second. Defaults to 0.20.
        ang_speed_limit: Angular speed limit in radians per second. Defaults to 1.00.
        lin_accel_limit: Linear acceleration limit. Defaults to 4.0.
        ang_accel_limit: Angular acceleration limit. Defaults to 8.0.
        hard_stop_on_zero: Whether zero actions reset velocity references. Defaults to True.
        backend: Pose backend name or alias. Defaults to "mink".
        ik_max_iters: Maximum IK iterations for backends that need it. Defaults to None.
        ik_damping: IK damping for backends that need it. Defaults to None.
        position_cost: Backend position task cost. Defaults to 1.0.
        orientation_cost: Backend orientation task cost. Defaults to 5.0.
        posture_cost: Backend posture task cost. Defaults to 1e-3.
        damping_cost: Backend damping task cost. Defaults to 1e-3.
        lm_damping: Levenberg-Marquardt damping value. Defaults to 1.0.
        qp_damping: QP damping value. Defaults to 1e-6.
        max_joint_step: Maximum joint step per solve. Defaults to 0.05.
        configuration_limit_gain: Configuration-limit gain in `(0, 1]`. Defaults to 0.95.
        pos_tol: Position tolerance for convergence. Defaults to 1e-4.
        rot_tol: Rotation tolerance for convergence. Defaults to 1e-4.
        kw: Additional keyword arguments forwarded to `Controller`.
        """  # 中文释义：初始化相对位姿 OSC 控制器；校验各配置项并构建后端与参考状态
        super().__init__(entity=entity, model=model, **kw)  # 调用基类初始化

        controller_name = "osc_pose"  # 定义控制器名称常量用于报错
        if normalized is None or clip is None or lin_scale is None or ang_scale is None:  # 若关键参数缺失
            raise ValueError(  # 报错：四个参数必填
                "osc_pose: 'normalized', 'clip', 'lin_scale', and "  # 错误消息第一行
                "'ang_scale' are required.",  # 错误消息第二行
            )

        lin_scale_value = require_positive_float(  # 校验线位移尺度为正浮点
            controller_name, "lin_scale", lin_scale  # 控制器名与参数名、值
        )
        ang_scale_value = require_positive_float(  # 校验角位移尺度为正浮点
            controller_name, "ang_scale", ang_scale  # 控制器名与参数名、值
        )
        mink_dt_value = require_positive_float(controller_name, "mink_dt", mink_dt)  # 校验 Mink 时间步长为正浮点
        mink_substeps_value = require_positive_int(  # 校验子步数为正整数
            controller_name,  # 控制器名
            "mink_substeps",  # 参数名
            mink_substeps,  # 参数值
        )
        lin_speed_limit_value = require_optional_positive_float(  # 校验线速度上限为可选正浮点
            controller_name,  # 控制器名
            "lin_speed_limit",  # 参数名
            lin_speed_limit,  # 参数值
        )
        ang_speed_limit_value = require_optional_positive_float(  # 校验角速度上限为可选正浮点
            controller_name,  # 控制器名
            "ang_speed_limit",  # 参数名
            ang_speed_limit,  # 参数值
        )
        lin_accel_limit_value = require_optional_positive_float(  # 校验线加速度上限为可选正浮点
            controller_name,  # 控制器名
            "lin_accel_limit",  # 参数名
            lin_accel_limit,  # 参数值
        )
        ang_accel_limit_value = require_optional_positive_float(  # 校验角加速度上限为可选正浮点
            controller_name,  # 控制器名
            "ang_accel_limit",  # 参数名
            ang_accel_limit,  # 参数值
        )
        lm_damping_value = require_nonnegative_float(  # 校验 LM 阻尼为非负浮点
            controller_name,  # 控制器名
            "lm_damping",  # 参数名
            lm_damping,  # 参数值
        )
        qp_damping_value = require_nonnegative_float(  # 校验 QP 阻尼为非负浮点
            controller_name,  # 控制器名
            "qp_damping",  # 参数名
            qp_damping,  # 参数值
        )
        max_joint_step_value = require_optional_positive_float(  # 校验最大关节步长为可选正浮点
            controller_name,  # 控制器名
            "max_joint_step",  # 参数名
            max_joint_step,  # 参数值
        )
        configuration_limit_gain_value = require_limit_gain(  # 校验配置限位增益在 (0,1]
            controller_name,  # 控制器名
            configuration_limit_gain,  # 参数值
        )
        pos_tol_value = require_nonnegative_float(controller_name, "pos_tol", pos_tol)  # 校验位置容差非负
        rot_tol_value = require_nonnegative_float(controller_name, "rot_tol", rot_tol)  # 校验旋转容差非负
        ik_max_iters_value = require_optional_positive_int(  # 校验最大 IK 迭代次数为可选正整数
            controller_name,  # 控制器名
            "ik_max_iters",  # 参数名
            ik_max_iters,  # 参数值
        )
        ik_damping_value = (  # 校验 IK 阻尼为可选非负浮点
            None  # 未提供时为 None
            if ik_damping is None  # 判断是否未提供
            else require_nonnegative_float(controller_name, "ik_damping", ik_damping)  # 否则校验为非负浮点
        )

        self.normalized = require_bool(controller_name, "normalized", normalized)  # 校验并保存归一化标志
        self.clip = require_bool(controller_name, "clip", clip)  # 校验并保存裁剪标志
        self.backend = normalize_pose_backend(controller_name, backend)  # 规范化并保存后端名
        self.lin_scale = lin_scale_value  # 保存线位移尺度
        self.ang_scale = ang_scale_value  # 保存角位移尺度
        self.mink_dt = mink_dt_value  # 保存 Mink 时间步长
        self.mink_substeps = mink_substeps_value  # 保存子步数
        self._integration_dt = self.mink_dt / float(self.mink_substeps)  # 计算每个子步的积分时间步长
        self.lin_speed_limit = lin_speed_limit_value  # 保存线速度上限
        self.ang_speed_limit = ang_speed_limit_value  # 保存角速度上限
        self.lin_accel_limit = lin_accel_limit_value  # 保存线加速度上限
        self.ang_accel_limit = ang_accel_limit_value  # 保存角加速度上限
        self.hard_stop_on_zero = require_bool(  # 校验并保存硬停止标志
            controller_name,  # 控制器名
            "hard_stop_on_zero",  # 参数名
            hard_stop_on_zero,  # 参数值
        )
        self.ik_max_iters = ik_max_iters_value  # 保存最大 IK 迭代次数
        self.ik_damping = ik_damping_value  # 保存 IK 阻尼

        self._link = self._get_end_effector_link()  # 获取末端执行器连杆句柄
        self._link_idx = self._link.idx_local  # 读取末端连杆的本地索引
        self._backend = make_pose_backend(  # 构建所选位姿后端
            controller_name=controller_name,  # 传入控制器名
            backend=self.backend,  # 传入后端名
            entity=self.entity,  # 传入实体
            model=self.model,  # 传入模型
            dofs_idx=self.dofs_idx,  # 传入受控自由度索引
            n_envs=self.n_envs,  # 传入环境数量
            device=self.device,  # 传入设备
            home_q=self.home_q,  # 传入零位配置
            dt=self.mink_dt,  # 传入时间步长
            solver=solver,  # 传入 QP 求解器
            frame_type=frame_type,  # 传入坐标系类型
            position_cost=position_cost,  # 传入位置代价
            orientation_cost=orientation_cost,  # 传入姿态代价
            posture_cost=posture_cost,  # 传入位形代价
            damping_cost=damping_cost,  # 传入阻尼代价
            lm_damping=lm_damping_value,  # 传入 LM 阻尼
            qp_damping=qp_damping_value,  # 传入 QP 阻尼
            max_joint_step=max_joint_step_value,  # 传入最大关节步长
            configuration_limit_gain=configuration_limit_gain_value,  # 传入配置限位增益
            pos_tol=pos_tol_value,  # 传入位置容差
            rot_tol=rot_tol_value,  # 传入旋转容差
            ik_max_iters=self.ik_max_iters,  # 传入最大 IK 迭代次数
            ik_damping=self.ik_damping,  # 传入 IK 阻尼
        )

        self._twist_ref: torch.Tensor | None = None  # 初始化扭转（速度）参考状态
        self._pos_ref: torch.Tensor | None = None  # 初始化位置参考状态
        self._quat_ref: torch.Tensor | None = None  # 初始化四元数参考状态
        self._ref_valid: torch.Tensor | None = None  # 初始化参考有效性掩码

    def post_build(self) -> None:
        """Build backend state after entity creation."""  # 中文释义：实体创建后构建后端状态
        super().post_build()  # 调用基类 post_build
        self._backend.build(end_link_name=self.model.end_link)  # 用末端连杆名构建后端

    def reset(self, env_idx: torch.Tensor | None = None) -> None:
        """Clear controller and backend solver state on environment reset.

        Args:
            env_idx: Environment indices to reset or sample. Defaults to None.
        """  # 中文释义：环境重置时清空控制器与后端求解器状态
        self._backend.reset(env_idx=env_idx)  # 重置后端状态
        indices = self._env_indices(env_idx)  # 规范化环境索引
        if indices is None:  # 若未指定索引（全量重置）
            self._twist_ref = None  # 清空扭转参考
            self._pos_ref = None  # 清空位置参考
            self._quat_ref = None  # 清空四元数参考
            self._ref_valid = None  # 清空有效性掩码
            return  # 提前返回
        if self._ref_valid is not None:  # 若已有有效性掩码
            self._ref_valid[indices] = False  # 将指定环境标记为无效
        if self._twist_ref is not None:  # 若已有扭转参考
            self._twist_ref[indices] = 0.0  # 将指定环境的扭转参考清零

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
            [
                -self.lin_scale,  # x 线位移下界
                -self.lin_scale,  # y 线位移下界
                -self.lin_scale,  # z 线位移下界
                -self.ang_scale,  # roll 下界
                -self.ang_scale,  # pitch 下界
                -self.ang_scale,  # yaw 下界
            ],
            dtype=torch.float32,  # float32 类型
        )
        return float_box(low, -low)  # 返回以 [low, -low] 为边界的 Box

    @torch.no_grad()
    def _apply_cmd(self, vec_2d: torch.Tensor) -> None:
        if self.backend == "genesis_internal":  # 若使用 Genesis 内部后端
            self._apply_cmd_genesis_internal(vec_2d)  # 走内部相对 OSC 指令路径
            return  # 提前返回

        v = self._expect_2d(vec_2d, 6).contiguous()  # 校验动作并转为 6 维 2D 连续张量
        dp = v[:, :3].contiguous()  # 取前 3 维作为线位移增量
        dr = v[:, 3:].contiguous()  # 取后 3 维作为角位移增量

        if self.normalized:  # 若为归一化动作
            if self.clip:  # 若需要裁剪
                dp = dp.clamp(-1.0, 1.0)  # 线位移裁剪到 [-1, 1]
                dr = dr.clamp(-1.0, 1.0)  # 角位移裁剪到 [-1, 1]
            dp = dp * self.lin_scale  # 线位移按尺度缩放
            dr = dr * self.ang_scale  # 角位移按尺度缩放
        elif self.clip:  # 非归一化但需要裁剪
            dp = dp.clamp(-self.lin_scale, self.lin_scale)  # 线位移裁剪到 ±lin_scale
            dr = dr.clamp(-self.ang_scale, self.ang_scale)  # 角位移裁剪到 ±ang_scale

        desired_twist = torch.cat(  # 由位移除以时间步长计算期望扭转（速度）
            [dp / self.mink_dt, dr / self.mink_dt],  # 线速度与角速度分量
            dim=1,  # 沿列拼接
        ).contiguous()  # 确保内存连续
        twist_cmd = self._shape_twist(desired_twist).contiguous()  # 经限速/限加速度整形后的扭转指令
        dp = (twist_cmd[:, :3] * self.mink_dt).contiguous()  # 线速度乘时间步长还原为位移
        dr = (twist_cmd[:, 3:] * self.mink_dt).contiguous()  # 角速度乘时间步长还原为角位移

        q_cur = self._full_qpos_template(v.shape[0]).contiguous()  # 取当前全自由度关节位置
        pos_cur, quat_cur = self._fk_pos_quat_2d(self._link_idx)  # 正运动学求当前末端位姿
        self._ensure_reference_state(pos_cur, quat_cur)  # 初始化或刷新参考状态

        zero_mask = (dp.abs().amax(dim=1) <= 1e-8) & (dr.abs().amax(dim=1) <= 1e-8)  # 判断各环境是否为零动作
        quat_delta = rpy_to_quat_wxyz_torch(dr).contiguous()  # 将角位移 RPY 转为四元数增量

        if zero_mask.any():  # 若存在零动作环境
            self._pos_ref[zero_mask] = pos_cur[zero_mask]  # 将零动作环境的位置参考对齐当前
            self._quat_ref[zero_mask] = quat_cur[zero_mask]  # 将零动作环境的四元数参考对齐当前

        move_mask = ~zero_mask  # 取非零动作环境掩码
        if move_mask.any():  # 若存在运动环境
            self._pos_ref[move_mask] = self._pos_ref[move_mask] + dp[move_mask]  # 位置参考累加线位移
            self._quat_ref[move_mask] = quat_mul_wxyz_torch(  # 四元数参考左乘增量
                quat_delta[move_mask],  # 四元数增量
                self._quat_ref[move_mask],  # 当前四元数参考
            )
            self._quat_ref[move_mask] = quat_normalize_torch(self._quat_ref[move_mask])  # 归一化四元数参考

        q_cmd = self._backend.solve_targets(  # 调用后端求解任务空间目标
            q_init=q_cur,  # 传入初始位形
            pos_tgt=self._pos_ref.contiguous(),  # 传入位置参考
            quat_tgt=quat_normalize_torch(self._quat_ref).contiguous(),  # 传入归一化四元数参考
            iterations=self.mink_substeps,  # 传入子步数
            integration_dt=self._integration_dt,  # 传入子步积分步长
            hold_mask=zero_mask if self.hard_stop_on_zero else None,  # 硬停止时对零动作环境保持位置
        )
        self._control_position(q_cmd)  # 下达求解出的关节位置指令

    def _ensure_reference_state(
        self,
        pos_cur: torch.Tensor,  # 当前末端位置
        quat_cur: torch.Tensor,  # 当前末端四元数
    ) -> None:
        """Initialize or refresh invalid per-env pose references."""  # 中文释义：初始化或刷新无效的各环境位姿参考
        if (  # 若参考状态未初始化或形状不匹配
            self._pos_ref is None  # 位置参考为空
            or self._quat_ref is None  # 四元数参考为空
            or self._pos_ref.shape != pos_cur.shape  # 位置参考形状不符
            or self._quat_ref.shape != quat_cur.shape  # 四元数参考形状不符
        ):
            self._pos_ref = pos_cur.clone()  # 用当前位置初始化位置参考
            self._quat_ref = quat_cur.clone()  # 用当前四元数初始化四元数参考
            self._ref_valid = torch.ones(  # 初始化有效性掩码为全 True
                pos_cur.shape[0],  # 批量大小
                dtype=torch.bool,  # 布尔类型
                device=pos_cur.device,  # 与位置同设备
            )
            return  # 提前返回

        if self._ref_valid is None or self._ref_valid.shape[0] != pos_cur.shape[0]:  # 若有效性掩码缺失或批量不符
            self._ref_valid = torch.ones(  # 重新初始化有效性掩码为全 True
                pos_cur.shape[0],  # 批量大小
                dtype=torch.bool,  # 布尔类型
                device=pos_cur.device,  # 与位置同设备
            )
            return  # 提前返回

        invalid = ~self._ref_valid  # 取无效环境掩码
        if invalid.any():  # 若存在无效环境
            self._pos_ref[invalid] = pos_cur[invalid]  # 将无效环境的位置参考刷新为当前
            self._quat_ref[invalid] = quat_cur[invalid]  # 将无效环境的四元数参考刷新为当前
            if self._twist_ref is not None:  # 若已有扭转参考
                self._twist_ref[invalid] = 0.0  # 将无效环境的扭转参考清零
            self._ref_valid[invalid] = True  # 标记为有效

    def _apply_cmd_genesis_internal(self, vec_2d: torch.Tensor) -> None:
        """Apply the Genesis internal relative OSC command path."""  # 中文释义：应用 Genesis 内部相对 OSC 指令路径
        v = self._expect_2d(vec_2d, 6).contiguous()  # 校验动作并转为 6 维 2D 连续张量
        dp = v[:, :3].contiguous()  # 取前 3 维作为线位移增量
        dr = v[:, 3:].contiguous()  # 取后 3 维作为角位移增量

        if self.normalized:  # 若为归一化动作
            if self.clip:  # 若需要裁剪
                dp = dp.clamp(-1.0, 1.0)  # 线位移裁剪到 [-1, 1]
                dr = dr.clamp(-1.0, 1.0)  # 角位移裁剪到 [-1, 1]
            dp = dp * self.lin_scale  # 线位移按尺度缩放
            dr = dr * self.ang_scale  # 角位移按尺度缩放
        elif self.clip:  # 非归一化但需要裁剪
            dp = dp.clamp(-self.lin_scale, self.lin_scale)  # 线位移裁剪到 ±lin_scale
            dr = dr.clamp(-self.ang_scale, self.ang_scale)  # 角位移裁剪到 ±ang_scale

        q_cmd = self._backend.solve_relative_delta(  # 调用内部后端求解相对增量
            link_idx_local=self._link_idx,  # 传入末端连杆本地索引
            dp=dp,  # 传入线位移增量
            dr=dr,  # 传入角位移增量
        )
        self._control_position(q_cmd)  # 下达求解出的关节位置指令

    def _shape_twist(self, desired_twist: torch.Tensor) -> torch.Tensor:
        desired = self._clamp_twist_limits(desired_twist.clone())  # 先按速度上限裁剪期望扭转

        if self._twist_ref is None or self._twist_ref.shape != desired.shape:  # 若扭转参考未初始化或形状不符
            self._twist_ref = torch.zeros_like(desired)  # 用零初始化扭转参考

        twist = self._twist_ref  # 取扭转参考张量
        zero_mask = desired.abs().amax(dim=1) <= 1e-8  # 判断各环境期望扭转是否为零
        move_mask = ~zero_mask  # 取运动环境掩码

        if zero_mask.any() and self.hard_stop_on_zero:  # 若零动作环境且硬停止开启
            twist[zero_mask] = 0.0  # 将零动作环境的扭转参考直接清零

        if move_mask.any():  # 若存在运动环境
            twist[move_mask] = twist[move_mask] + self._limit_twist_delta(  # 按加速度上限累加扭转变化量
                desired[move_mask] - twist[move_mask],  # 期望与当前扭转之差
            )

        if zero_mask.any() and not self.hard_stop_on_zero:  # 若零动作环境且硬停止关闭
            twist[zero_mask] = self._decay_twist(twist[zero_mask])  # 让零动作环境的扭转向零衰减

        return twist.clone()  # 返回整形后的扭转副本

    def _clamp_twist_limits(self, twist: torch.Tensor) -> torch.Tensor:
        """Clamp linear and angular twist magnitudes to configured speed limits."""  # 中文释义：将线/角扭转幅值裁剪到配置的速度上限
        if self.lin_speed_limit is not None:  # 若设置了线速度上限
            twist[:, :3] = twist[:, :3].clamp(  # 裁剪线速度分量
                -self.lin_speed_limit,  # 下界
                self.lin_speed_limit,  # 上界
            )
        if self.ang_speed_limit is not None:  # 若设置了角速度上限
            twist[:, 3:] = twist[:, 3:].clamp(  # 裁剪角速度分量
                -self.ang_speed_limit,  # 下界
                self.ang_speed_limit,  # 上界
            )
        return twist  # 返回裁剪后的扭转

    def _limit_twist_delta(self, delta: torch.Tensor) -> torch.Tensor:
        """Clamp twist deltas to configured acceleration limits."""  # 中文释义：将扭转变化量裁剪到配置的加速度上限
        if self.lin_accel_limit is not None:  # 若设置了线加速度上限
            lin_step = self.lin_accel_limit * self.mink_dt  # 由加速度上限计算单步允许的线速度变化量
            delta[:, :3] = delta[:, :3].clamp(-lin_step, lin_step)  # 裁剪线速度变化量
        if self.ang_accel_limit is not None:  # 若设置了角加速度上限
            ang_step = self.ang_accel_limit * self.mink_dt  # 由加速度上限计算单步允许的角速度变化量
            delta[:, 3:] = delta[:, 3:].clamp(-ang_step, ang_step)  # 裁剪角速度变化量
        return delta  # 返回裁剪后的变化量

    def _decay_twist(self, twist: torch.Tensor) -> torch.Tensor:
        """Relax twist toward zero while respecting acceleration limits."""  # 中文释义：在加速度限制内让扭转向零松弛
        if self.lin_accel_limit is None and self.ang_accel_limit is None:  # 若未设置任何加速度上限
            return torch.zeros_like(twist)  # 直接返回全零
        return twist + self._limit_twist_delta(-twist)  # 否则按加速度上限向零衰减
