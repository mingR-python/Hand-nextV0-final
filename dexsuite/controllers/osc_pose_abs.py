"""Provide operational-space control for absolute end-effector pose offsets."""  # 中文释义：提供末端执行器绝对位姿偏移的操作空间控制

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
    require_positive_float,  # 校验正浮点
    require_positive_int,  # 校验正整数
    require_positive_vector,  # 校验正向量
)


@register_controller("osc_pose_abs")  # 以名称 "osc_pose_abs" 注册该控制器
class OSCPoseAbsoluteController(Controller):
    """Control absolute end-effector offsets from the origin pose."""  # 中文释义：控制末端执行器相对原点位姿的绝对偏移

    def __init__(
        self,
        *,
        entity: Any,  # 要控制的 Genesis 实体
        model: Any,  # 与实体关联的机器人组件模型
        normalized: bool | None,  # 动作是否归一化
        clip: bool | None,  # 求解前是否裁剪动作
        lin_range: tuple[float, float, float] | None,  # 线偏移范围（米）
        ang_range: tuple[float, float, float] | None,  # 角偏移范围（弧度）
        backend: str = "mink",  # 位姿后端名称或别名，默认 mink
        mink_dt: float = 0.05,  # Mink 控制时间步长（秒），默认 0.05
        mink_substeps: int = 8,  # 微分 IK 子步数，默认 8
        solver: str = "quadprog",  # QP 求解器名称，默认 quadprog
        frame_type: str = "body",  # 后端任务坐标系类型，默认 body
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
        ik_max_iters: int = 100,  # 后端所需的最大 IK 迭代次数，默认 100
        ik_damping: float = 0.05,  # 后端所需的 IK 阻尼，默认 0.05
        **kw: Any,  # 转发给 Controller 的额外关键字参数
    ) -> None:
        """Initialize the object.

        Args:
        entity: Genesis entity to control.
        model: Robot component model associated with the entity.
        normalized: Whether actions are normalized.
        clip: Whether to clip actions before solving.
        lin_range: Linear offset range in meters.
        ang_range: Angular offset range in radians.
        backend: Pose backend name or alias. Defaults to "mink".
        mink_dt: Mink control time step in seconds. Defaults to 0.05.
        mink_substeps: Number of differential IK substeps. Defaults to 8.
        solver: QP solver name. Defaults to "quadprog".
        frame_type: Backend task frame type. Defaults to "body".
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
        ik_max_iters: Maximum IK iterations for backends that need it. Defaults to None.
        ik_damping: IK damping for backends that need it. Defaults to None.
        kw: Additional keyword arguments forwarded to `Controller`.
        """  # 中文释义：初始化绝对位姿偏移 OSC 控制器；校验各配置项并构建后端与原点状态
        super().__init__(entity=entity, model=model, **kw)  # 调用基类初始化

        controller_name = "osc_pose_abs"  # 定义控制器名称常量用于报错
        if normalized is None or clip is None or lin_range is None or ang_range is None:  # 若关键参数缺失
            raise ValueError(  # 报错：四个参数必填
                "osc_pose_abs: 'normalized', 'clip', 'lin_range', and "  # 错误消息第一行
                "'ang_range' are required.",  # 错误消息第二行
            )

        lin_range_value = require_positive_vector(  # 校验线偏移范围为正向量
            controller_name,  # 控制器名
            "lin_range",  # 参数名
            lin_range,  # 参数值
            length=3,  # 要求 3 个元素
        )
        ang_range_value = require_positive_vector(  # 校验角偏移范围为正向量
            controller_name,  # 控制器名
            "ang_range",  # 参数名
            ang_range,  # 参数值
            length=3,  # 要求 3 个元素
        )
        mink_dt_value = require_positive_float(controller_name, "mink_dt", mink_dt)  # 校验 Mink 时间步长为正浮点
        mink_substeps_value = require_positive_int(  # 校验子步数为正整数
            controller_name,  # 控制器名
            "mink_substeps",  # 参数名
            mink_substeps,  # 参数值
        )
        ik_max_iters_value = require_positive_int(  # 校验最大 IK 迭代次数为正整数
            controller_name,  # 控制器名
            "ik_max_iters",  # 参数名
            ik_max_iters,  # 参数值
        )
        ik_damping_value = require_nonnegative_float(  # 校验 IK 阻尼为非负浮点
            controller_name,  # 控制器名
            "ik_damping",  # 参数名
            ik_damping,  # 参数值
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
        max_joint_step_value = (  # 校验最大关节步长为可选正浮点
            None  # 未提供时为 None
            if max_joint_step is None  # 判断是否未提供
            else require_positive_float(  # 否则校验为正浮点
                controller_name, "max_joint_step", max_joint_step  # 控制器名与参数
            )
        )
        configuration_limit_gain_value = require_limit_gain(  # 校验配置限位增益在 (0,1]
            controller_name,  # 控制器名
            configuration_limit_gain,  # 参数值
        )
        pos_tol_value = require_nonnegative_float(controller_name, "pos_tol", pos_tol)  # 校验位置容差非负
        rot_tol_value = require_nonnegative_float(controller_name, "rot_tol", rot_tol)  # 校验旋转容差非负

        self.normalized = require_bool(controller_name, "normalized", normalized)  # 校验并保存归一化标志
        self.clip = require_bool(controller_name, "clip", clip)  # 校验并保存裁剪标志
        self.backend = normalize_pose_backend(controller_name, backend)  # 规范化并保存后端名
        self.lin_range = torch.tensor(  # 将线偏移范围转为设备上的张量
            lin_range_value,  # 校验后的线范围
            dtype=torch.float32,  # float32 类型
            device=self.device,  # 放到设备
        ).contiguous()  # 确保内存连续
        self.ang_range = torch.tensor(  # 将角偏移范围转为设备上的张量
            ang_range_value,  # 校验后的角范围
            dtype=torch.float32,  # float32 类型
            device=self.device,  # 放到设备
        ).contiguous()  # 确保内存连续
        self.mink_dt = mink_dt_value  # 保存 Mink 时间步长
        self.mink_substeps = mink_substeps_value  # 保存子步数
        self._integration_dt = self.mink_dt / float(self.mink_substeps)  # 计算每个子步的积分时间步长
        self.ik_max_iters = ik_max_iters_value  # 保存最大 IK 迭代次数
        self.ik_damping = ik_damping_value  # 保存 IK 阻尼

        self._link = self._get_end_effector_link()  # 获取末端执行器连杆句柄
        self._link_idx = self._link.idx_local  # 读取末端连杆的本地索引
        self._origin_pos: torch.Tensor | None = None  # 初始化绝对原点位置
        self._origin_quat: torch.Tensor | None = None  # 初始化绝对原点四元数
        self._origin_valid: torch.Tensor | None = None  # 初始化原点有效性掩码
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

    def post_build(self) -> None:
        """Build backend state after entity creation."""  # 中文释义：实体创建后构建后端状态
        super().post_build()  # 调用基类 post_build
        self._backend.build(end_link_name=self.model.end_link)  # 用末端连杆名构建后端

    def reset(self, env_idx: torch.Tensor | None = None) -> None:
        """Clear absolute-origin and backend state on environment reset.

        Args:
            env_idx: Environment indices to reset or sample. Defaults to None.
        """  # 中文释义：环境重置时清空绝对原点与后端状态
        self._backend.reset(env_idx=env_idx)  # 重置后端状态
        indices = self._env_indices(env_idx)  # 规范化环境索引
        if indices is None:  # 若未指定索引（全量重置）
            self._origin_pos = None  # 清空原点位置
            self._origin_quat = None  # 清空原点四元数
            self._origin_valid = None  # 清空有效性掩码
            return  # 提前返回
        if self._origin_valid is not None:  # 若已有有效性掩码
            self._origin_valid[indices] = False  # 将指定环境标记为无效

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
        low = torch.cat((-self.lin_range, -self.ang_range), dim=0)  # 拼接线/角偏移下界
        return float_box(low, -low)  # 返回以 [low, -low] 为边界的 Box

    @torch.no_grad()
    def _apply_cmd(self, vec_2d: torch.Tensor) -> None:
        v = self._expect_2d(vec_2d, 6).contiguous()  # 校验动作并转为 6 维 2D 连续张量
        self._ensure_origin_state()  # 初始化或刷新绝对原点状态
        dp = v[:, :3].contiguous()  # 取前 3 维作为线偏移
        dr = v[:, 3:].contiguous()  # 取后 3 维作为角偏移

        if self.normalized:  # 若为归一化动作
            if self.clip:  # 若需要裁剪
                dp = dp.clamp(-1.0, 1.0)  # 线偏移裁剪到 [-1, 1]
                dr = dr.clamp(-1.0, 1.0)  # 角偏移裁剪到 [-1, 1]
            dp = dp * self.lin_range  # 线偏移按范围缩放
            dr = dr * self.ang_range  # 角偏移按范围缩放
        elif self.clip:  # 非归一化但需要裁剪
            dp = torch.min(torch.max(dp, -self.lin_range), self.lin_range)  # 线偏移裁剪到 ±lin_range
            dr = torch.min(torch.max(dr, -self.ang_range), self.ang_range)  # 角偏移裁剪到 ±ang_range

        pos_tgt = (self._origin_pos + dp).contiguous()  # 原点位置加线偏移得到目标位置
        quat_delta = rpy_to_quat_wxyz_torch(dr).contiguous()  # 将角偏移 RPY 转为四元数增量
        quat_tgt = quat_mul_wxyz_torch(quat_delta, self._origin_quat).contiguous()  # 原点四元数左乘增量得到目标四元数
        quat_tgt = quat_normalize_torch(quat_tgt).contiguous()  # 归一化目标四元数

        q_seed = self._full_qpos_template(v.shape[0]).contiguous()  # 取当前全自由度关节位置作为种子
        q_cmd = self._backend.solve_targets(  # 调用后端求解任务空间目标
            q_init=q_seed,  # 传入初始位形
            pos_tgt=pos_tgt,  # 传入目标位置
            quat_tgt=quat_tgt,  # 传入目标四元数
            iterations=self.mink_substeps,  # 传入子步数
            integration_dt=self._integration_dt,  # 传入子步积分步长
        )
        self._control_position(q_cmd)  # 下达求解出的关节位置指令

    def _ensure_origin_state(self) -> None:
        """Initialize or refresh invalid per-env absolute origins."""  # 中文释义：初始化或刷新无效的各环境绝对原点
        pos_cur, quat_cur = self._fk_pos_quat_2d(self._link_idx)  # 正运动学求当前末端位姿
        if (  # 若原点状态未初始化或形状不匹配
            self._origin_pos is None  # 原点位置为空
            or self._origin_quat is None  # 原点四元数为空
            or self._origin_pos.shape != pos_cur.shape  # 原点位置形状不符
            or self._origin_quat.shape != quat_cur.shape  # 原点四元数形状不符
        ):
            self._origin_pos = pos_cur.clone()  # 用当前位置初始化原点位置
            self._origin_quat = quat_cur.clone()  # 用当前四元数初始化原点四元数
            self._origin_valid = torch.ones(  # 初始化有效性掩码为全 True
                pos_cur.shape[0],  # 批量大小
                dtype=torch.bool,  # 布尔类型
                device=pos_cur.device,  # 与位置同设备
            )
            return  # 提前返回

        if (  # 若有效性掩码缺失或批量不符
            self._origin_valid is None  # 掩码为空
            or self._origin_valid.shape[0] != pos_cur.shape[0]  # 批量大小不符
        ):
            self._origin_valid = torch.ones(  # 重新初始化有效性掩码为全 True
                pos_cur.shape[0],  # 批量大小
                dtype=torch.bool,  # 布尔类型
                device=pos_cur.device,  # 与位置同设备
            )
            return  # 提前返回

        invalid = ~self._origin_valid  # 取无效环境掩码
        if invalid.any():  # 若存在无效环境
            self._origin_pos[invalid] = pos_cur[invalid]  # 将无效环境的原点位置刷新为当前
            self._origin_quat[invalid] = quat_cur[invalid]  # 将无效环境的原点四元数刷新为当前
            self._origin_valid[invalid] = True  # 标记为有效
