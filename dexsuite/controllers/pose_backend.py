"""Create shared pose-controller backends from normalized configuration."""  # 中文释义：从规范化配置创建共享的位姿控制器后端

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

from typing import TYPE_CHECKING, Any  # TYPE_CHECKING 用于仅类型检查的导入；Any 表示任意类型

if TYPE_CHECKING:  # 仅类型检查阶段生效，运行时不执行
    import torch  # 仅在类型检查时导入 torch，用于类型标注

CostSpec = float | list[float] | tuple[float, ...]  # 定义代价规格类型：标量、列表或元组


def make_pose_backend(
    *,
    controller_name: str,  # 控制器名称（用于报错消息）
    backend: str,  # 后端名称或别名
    entity: Any,  # 控制器或后端使用的 Genesis 实体
    model: Any,  # 与实体关联的机器人组件模型
    dofs_idx: list[int],  # 实体中受控自由度的索引
    n_envs: int,  # 并行环境数量
    device: torch.device,  # 张量使用的 torch 设备
    home_q: torch.Tensor | None,  # 受控自由度的零位（home）关节配置
    dt: float,  # 控制器时间步长（秒）
    solver: str | None,  # QP 求解器名称
    frame_type: str | None,  # 后端任务坐标系类型
    position_cost: CostSpec,  # 后端位置任务代价
    orientation_cost: CostSpec,  # 后端姿态任务代价
    posture_cost: CostSpec,  # 后端姿态（关节位形）任务代价
    damping_cost: CostSpec,  # 后端阻尼任务代价
    lm_damping: float,  # Levenberg-Marquardt 阻尼值
    qp_damping: float,  # QP 阻尼值
    max_joint_step: float | None,  # 每次求解的最大关节步长
    configuration_limit_gain: float,  # 配置限位增益，范围 (0, 1]
    pos_tol: float,  # 收敛的位置容差
    rot_tol: float,  # 收敛的旋转容差
    ik_max_iters: int | None = None,  # 最大 IK 迭代次数，默认为 None
    ik_damping: float | None = None,  # IK 阻尼值，默认为 None
    ik_max_step: float | None = None,  # 每次 IK 求解的最大关节步长，默认为 None
) -> Any:
    """Build the selected pose backend from normalized controller config.

    Args:
        controller_name: Controller name used in validation error messages.
        backend: Pose backend name or alias.
        entity: Genesis entity used by the controller or backend.
        model: Robot component model associated with the entity.
        dofs_idx: Controlled DoF indices in the entity.
        n_envs: Number of parallel environments.
        device: Torch device used for tensors.
        home_q: Home joint configuration for controlled DoFs.
        dt: Controller time step in seconds.
        solver: QP solver name.
        frame_type: Backend task frame type.
        position_cost: Backend position task cost.
        orientation_cost: Backend orientation task cost.
        posture_cost: Backend posture task cost.
        damping_cost: Backend damping task cost.
        lm_damping: Levenberg-Marquardt damping value.
        qp_damping: QP damping value.
        max_joint_step: Maximum joint step per solve.
        configuration_limit_gain: Configuration-limit gain in `(0, 1]`.
        pos_tol: Position tolerance for convergence.
        rot_tol: Rotation tolerance for convergence.
        ik_max_iters: Maximum IK iterations. Defaults to None.
        ik_damping: IK damping value. Defaults to None.
        ik_max_step: Maximum joint step per IK solve. Defaults to None.
    """  # 中文释义：根据规范化的控制器配置构建所选位姿后端
    if backend == "genesis_internal":  # 若后端为 genesis_internal
        from dexsuite.controllers.backends.genesis_internal import (  # 延迟导入 Genesis 内部后端工厂函数
            make_pose_backend as make_genesis_backend,  # 别名 make_genesis_backend
        )

        return make_genesis_backend(  # 调用 Genesis 内部后端工厂构建并返回
            controller_name=controller_name,  # 传入控制器名
            entity=entity,  # 传入实体
            dofs_idx=dofs_idx,  # 传入受控自由度索引
            n_envs=n_envs,  # 传入环境数量
            device=device,  # 传入设备
            home_q=home_q,  # 传入零位配置
            ik_max_iters=ik_max_iters,  # 传入最大 IK 迭代次数
            ik_damping=ik_damping,  # 传入 IK 阻尼
            ik_max_step=ik_max_step,  # 传入最大 IK 步长
        )

    from dexsuite.controllers.backends.mink import (  # 延迟导入 Mink 后端工厂函数
        make_pose_backend as make_mink_backend,  # 别名 make_mink_backend
    )

    return make_mink_backend(  # 调用 Mink 后端工厂构建并返回
        controller_name=controller_name,  # 传入控制器名
        model=model,  # 传入机器人模型
        dofs_idx=dofs_idx,  # 传入受控自由度索引
        n_envs=n_envs,  # 传入环境数量
        device=device,  # 传入设备
        dt=dt,  # 传入时间步长
        solver=solver,  # 传入 QP 求解器
        frame_type=frame_type,  # 传入坐标系类型
        position_cost=position_cost,  # 传入位置代价
        orientation_cost=orientation_cost,  # 传入姿态代价
        posture_cost=posture_cost,  # 传入位形代价
        damping_cost=damping_cost,  # 传入阻尼代价
        lm_damping=lm_damping,  # 传入 LM 阻尼
        qp_damping=qp_damping,  # 传入 QP 阻尼
        max_joint_step=max_joint_step,  # 传入最大关节步长
        configuration_limit_gain=configuration_limit_gain,  # 传入配置限位增益
        pos_tol=pos_tol,  # 传入位置容差
        rot_tol=rot_tol,  # 传入旋转容差
    )
