"""Provide the Mink-backed differential IK backend for pose controllers."""  # 模块文档：基于 Mink 的位姿控制器微分逆运动学后端

from __future__ import annotations  # 启用延迟注解求值，允许类型注解引用尚未定义的名字

from dataclasses import dataclass  # 数据类装饰器，用于定义轻量状态容器
from pathlib import Path  # 路径处理，用于解析与校验模型路径
from typing import TYPE_CHECKING, Any  # TYPE_CHECKING 控制仅类型检查时导入；Any 表示任意类型

import mink  # Mink 微分逆运动学库，提供配置、任务、限位与求解器
import mujoco  # MuJoCo 物理引擎，用于加载 MJCF 模型
import numpy as np  # 数值计算库，处理数组与数值校验
import qpsolvers  # 二次规划求解器集合，用于查询可用 QP 求解器
import torch  # PyTorch 张量计算，处理批量输入输出

from dexsuite.utils.orientation_utils import quat_to_rotmat_wxyz_torch  # 四元数(wxyz 顺序)转旋转矩阵

if TYPE_CHECKING:  # 仅在类型检查时执行，避免运行时额外导入
    from collections.abc import Sequence  # 序列抽象基类，仅用于类型注解

CostSpec = float | list[float] | tuple[float, ...]  # 代价参数类型：标量、浮点列表或浮点元组


def _resolve_model_path(*, controller_name: str, model: Any) -> Path:  # 解析并校验模型的 MJCF/XML 路径
    model_path = getattr(model, "model_path", None)  # 从模型对象读取 model_path 属性，缺失时返回 None
    if not model_path:  # 若未提供模型路径（None 或空字符串）
        raise ValueError(f"{controller_name}: model must define model_path.")  # 报错：模型必须定义 model_path

    resolved = Path(model_path).expanduser()  # 转为 Path 对象，并展开 ~ 用户主目录符号
    if not resolved.exists():  # 若解析后的路径不存在
        raise ValueError(f"{controller_name}: model_path does not exist: {resolved}")  # 报错并输出实际检查的路径
    if resolved.suffix.lower() != ".xml":  # 若扩展名不是 .xml（不区分大小写）
        raise ValueError(  # 抛出异常：Mink 目前只接受 MJCF/XML 模型
            f"{controller_name}: Mink currently requires an MJCF/XML model_path.",  # 错误信息：说明需要 MJCF/XML 路径
        )  # 结束 raise ValueError 调用
    return resolved  # 返回校验通过的模型路径


def _validate_backend_options(  # 校验后端求解器与任务帧类型配置是否合法
    *,  # 以下参数仅限关键字传入
    controller_name: str,  # 控制器名称，用于错误信息
    solver: str,  # 待使用的 QP 求解器名称
    frame_type: str,  # 待使用的 Mink 任务帧类型
) -> None:  # 无返回值，仅执行校验
    if frame_type not in mink.SUPPORTED_FRAMES:  # 若帧类型不在 Mink 支持集合中
        raise ValueError(  # 抛出异常：帧类型非法
            f"{controller_name}: frame_type must be one of "  # 错误信息前缀：frame_type 必须属于以下之一
            f"{sorted(mink.SUPPORTED_FRAMES)}, got {frame_type!r}.",  # 列出支持的帧类型并给出当前值
        )  # 结束 raise ValueError 调用

    available = set(qpsolvers.available_solvers)  # 获取当前环境所有可用的 QP 求解器名称集合
    if solver not in available:  # 若请求的求解器不在可用集合中
        raise ValueError(  # 抛出异常：求解器不可用
            f"{controller_name}: solver {solver!r} is not available. "  # 错误信息：指定求解器不可用
            f"Available solvers: {sorted(available)}.",  # 列出当前可用的求解器
        )  # 结束 raise ValueError 调用


def as_cost_array(  # 校验并归一化 Mink 任务代价参数
    value: CostSpec,  # 待校验的代价取值（标量、列表或元组）
    *,  # 以下参数仅限关键字传入
    controller_name: str,  # 控制器名称，用于错误信息
    name: str,  # 选项名称，用于错误信息
) -> np.ndarray:  # 返回 float64 的 NumPy 数组
    """Validate and normalize a Mink task cost specification.

    Args:
        value: Candidate value to validate or normalize.
        controller_name: Controller name used in validation error messages.
        name: Option name used in validation error messages.
    """  # 函数文档字符串（原文保持不变）
    cost = np.asarray(value, dtype=np.float64)  # 将输入转换为 float64 数组
    if cost.ndim > 1:  # 若维数超过 1（既非标量也非一维序列）
        raise ValueError(f"{controller_name}: {name} must be a scalar or 1D sequence.")  # 报错：必须为标量或一维序列
    if cost.size == 0:  # 若数组为空
        raise ValueError(f"{controller_name}: {name} cannot be empty.")  # 报错：不能为空
    if not np.all(np.isfinite(cost)):  # 若包含 NaN 或无穷大
        raise ValueError(f"{controller_name}: {name} must be finite.")  # 报错：必须全为有限值
    if np.any(cost < 0.0):  # 若存在负值
        raise ValueError(f"{controller_name}: {name} must be >= 0.")  # 报错：代价必须非负
    return cost  # 返回校验后的 float64 数组


def make_pose_backend(  # 从控制器配置值构造 MinkPoseBackend 的工厂函数
    *,  # 以下参数仅限关键字传入
    controller_name: str,  # 控制器名称，用于校验错误信息
    model: Any,  # 与实体关联的机器人组件模型
    dofs_idx: list[int],  # 受控自由度在实体中的索引列表
    n_envs: int,  # 并行环境数量
    device: torch.device,  # 张量所在的计算设备
    dt: float,  # 控制器时间步长（秒）
    solver: str | None,  # QP 求解器名称，None 时使用默认值
    frame_type: str | None,  # 任务帧类型，None 时使用默认值
    position_cost: CostSpec,  # 位置任务代价
    orientation_cost: CostSpec,  # 姿态任务代价
    posture_cost: CostSpec,  # 姿态回中(posture)任务代价
    damping_cost: CostSpec,  # 阻尼任务代价
    lm_damping: float,  # Levenberg-Marquardt 阻尼系数
    qp_damping: float,  # 二次规划(QP)阻尼系数
    max_joint_step: float | None,  # 单次求解的最大关节步长，None 表示不限制
    configuration_limit_gain: float,  # 关节配置限位增益，取值在 (0, 1]
    pos_tol: float,  # 位置收敛容差（米）
    rot_tol: float,  # 旋转收敛容差（弧度）
) -> MinkPoseBackend:  # 返回构建好的 Mink 位姿后端实例
    """Build a ``MinkPoseBackend`` from controller-facing config values.

    Args:
        controller_name: Controller name used in validation error messages.
        model: Robot component model associated with the entity.
        dofs_idx: Controlled DoF indices in the entity.
        n_envs: Number of parallel environments.
        device: Torch device used for tensors.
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
    """
    return MinkPoseBackend(  # 构造并返回后端实例
        controller_name=controller_name,  # 传入控制器名称
        model=model,  # 传入机器人组件模型
        dofs_idx=dofs_idx,  # 传入受控自由度索引
        n_envs=n_envs,  # 传入并行环境数量
        device=device,  # 传入计算设备
        control_dt=dt,  # 控制时间步长取 dt
        velocity_dt=dt,  # 速度积分时间步长同样取 dt
        solver=str(solver or "quadprog"),  # 求解器名称，None 时默认使用 quadprog
        frame_type=str(frame_type or "body"),  # 帧类型，None 时默认使用 body
        position_cost=as_cost_array(  # 校验并归一化位置代价
            position_cost,  # 待校验的位置代价
            controller_name=controller_name,  # 错误信息用控制器名
            name="position_cost",  # 错误信息用选项名
        ),  # 结束位置代价 as_cost_array 调用
        orientation_cost=as_cost_array(  # 校验并归一化姿态代价
            orientation_cost,  # 待校验的姿态代价
            controller_name=controller_name,  # 错误信息用控制器名
            name="orientation_cost",  # 错误信息用选项名
        ),  # 结束姿态代价 as_cost_array 调用
        posture_cost=as_cost_array(  # 校验并归一化姿态回中代价
            posture_cost,  # 待校验的姿态回中代价
            controller_name=controller_name,  # 错误信息用控制器名
            name="posture_cost",  # 错误信息用选项名
        ),  # 结束姿态回中代价 as_cost_array 调用
        damping_cost=as_cost_array(  # 校验并归一化阻尼代价
            damping_cost,  # 待校验的阻尼代价
            controller_name=controller_name,  # 错误信息用控制器名
            name="damping_cost",  # 错误信息用选项名
        ),  # 结束阻尼代价 as_cost_array 调用
        lm_damping=lm_damping,  # 传入 LM 阻尼系数
        qp_damping=qp_damping,  # 传入 QP 阻尼系数
        max_joint_step=max_joint_step,  # 传入最大关节步长（可为 None）
        configuration_limit_gain=configuration_limit_gain,  # 传入配置限位增益
        pos_tol=pos_tol,  # 传入位置收敛容差
        rot_tol=rot_tol,  # 传入旋转收敛容差
    )  # 结束 MinkPoseBackend 构造


@dataclass(slots=True)  # 使用 slots 的精简数据类，减少属性字典开销
class _MinkEnvState:  # 单个环境的 Mink 求解状态容器
    configuration: mink.Configuration  # Mink 机器人配置（关节角与积分状态）
    position_task: mink.FrameTask  # 位置跟踪任务
    orientation_task: mink.FrameTask  # 姿态跟踪任务
    posture_task: mink.PostureTask  # 姿态回中任务
    damping_task: mink.DampingTask  # 阻尼任务
    limits: tuple[mink.Limit, ...]  # 限位约束元组（配置限位、速度限位）
    constraints: tuple[mink.Task, ...]  # 额外任务约束元组（如自由度冻结）
    posture_target_q: np.ndarray | None = None  # 姿态回中目标关节角，None 表示尚未设置

    @property  # 以属性方式暴露任务序列
    def tasks(  # 返回供 Mink 求解的任务序列
        self,  # 实例自身
    ) -> tuple[mink.FrameTask, mink.FrameTask, mink.PostureTask, mink.DampingTask]:  # 返回四个任务的元组
        """Return the task sequence passed to Mink in solver order."""  # 文档字符串：按求解顺序返回任务序列（原样保留）
        return (  # 按求解器期望的顺序返回任务
            self.position_task,  # 第一项：位置任务
            self.orientation_task,  # 第二项：姿态任务
            self.posture_task,  # 第三项：姿态回中任务
            self.damping_task,  # 第四项：阻尼任务
        )  # 结束任务元组构造


class MinkPoseBackend:  # Mink 后端：管理各环境共享状态与求解循环
    """Manage shared per-env Mink state and solve loops for pose controllers."""  # 文档字符串：为位姿控制器管理逐环境 Mink 状态与求解循环（原样保留）

    def __init__(  # 构造后端并保存所有配置参数
        self,  # 实例自身
        *,  # 以下参数仅限关键字传入
        controller_name: str,  # 控制器名称，用于校验错误信息
        model: Any,  # 与受控实体关联的机器人组件模型
        dofs_idx: list[int],  # 受控自由度在实体中的索引
        n_envs: int,  # 并行环境数量
        device: torch.device,  # 张量所在的计算设备
        control_dt: float,  # 控制器时间步长（秒）
        velocity_dt: float | None = None,  # 速度积分时间步长（秒），None 时回退为 control_dt
        solver: str = "quadprog",  # Mink 使用的 QP 求解器名称
        frame_type: str = "body",  # 传给 Mink 的任务帧类型
        position_cost: np.ndarray,  # 位置任务代价
        orientation_cost: np.ndarray,  # 姿态任务代价
        posture_cost: np.ndarray,  # 姿态回中任务代价
        damping_cost: np.ndarray,  # 阻尼任务代价
        lm_damping: float,  # Levenberg-Marquardt 阻尼系数
        qp_damping: float,  # QP 阻尼系数
        max_joint_step: float | None,  # 单次求解最大关节步长，None 表示不限制
        configuration_limit_gain: float,  # 配置限位增益，取值在 (0, 1]
        pos_tol: float,  # 位置收敛容差（米）
        rot_tol: float,  # 旋转收敛容差（弧度）
    ) -> None:  # 构造函数无返回值
        """Initialize the object.

        Args:
        controller_name: Controller name used in validation error messages.
        model: Robot component model associated with the controlled entity.
        dofs_idx: Controlled DoF indices in the entity.
        n_envs: Number of parallel environments.
        device: Torch device used for tensors.
        control_dt: Controller time step in seconds.
        velocity_dt: Velocity integration time step in seconds.
        solver: Mink QP solver name.
        frame_type: Task frame type passed to Mink.
        position_cost: Position task cost specification.
        orientation_cost: Orientation task cost specification.
        posture_cost: Posture task cost specification.
        damping_cost: Damping task cost specification.
        lm_damping: Levenberg-Marquardt damping value.
        qp_damping: QP damping value.
        max_joint_step: Maximum joint step per solve, or `None`.
        configuration_limit_gain: Configuration-limit gain in `(0, 1]`.
        pos_tol: Position tolerance for convergence.
        rot_tol: Rotation tolerance for convergence.
        """
        self.controller_name = controller_name  # 保存控制器名称
        self.model = model  # 保存机器人组件模型
        self.dofs_idx = list(dofs_idx)  # 复制受控自由度索引为列表
        self.n_envs = int(n_envs)  # 保存并行环境数量（整数）
        self.device = device  # 保存计算设备
        self.control_dt = float(control_dt)  # 保存控制步长（秒）
        self.velocity_dt = float(velocity_dt if velocity_dt is not None else control_dt)  # 速度积分步长，None 时用控制步长
        self.solver = str(solver).lower()  # 保存小写化的求解器名称
        self.frame_type = str(frame_type).lower()  # 保存小写化的任务帧类型
        self.position_cost = position_cost  # 保存位置任务代价
        self.orientation_cost = orientation_cost  # 保存姿态任务代价
        self.posture_cost = posture_cost  # 保存姿态回中任务代价
        self.damping_cost = damping_cost  # 保存阻尼任务代价
        self.lm_damping = float(lm_damping)  # 保存 LM 阻尼系数
        self.qp_damping = float(qp_damping)  # 保存 QP 阻尼系数
        self.max_joint_step = None if max_joint_step is None else float(max_joint_step)  # 保存最大关节步长（None 保持 None）
        self.configuration_limit_gain = float(configuration_limit_gain)  # 保存配置限位增益
        self.pos_tol = float(pos_tol)  # 保存位置收敛容差（米）
        self.rot_tol = float(rot_tol)  # 保存旋转收敛容差（弧度）

        self._model_path = _resolve_model_path(  # 解析并校验模型路径
            controller_name=controller_name,  # 错误信息用控制器名
            model=model,  # 待解析的模型
        )  # 结束模型路径解析调用
        _validate_backend_options(  # 校验求解器与帧类型是否可用
            controller_name=controller_name,  # 错误信息用控制器名
            solver=self.solver,  # 小写化后的求解器名
            frame_type=self.frame_type,  # 小写化后的帧类型
        )  # 结束后端配置校验调用

        self._end_link_name: str | None = None  # 末端连杆名称，build() 时设置
        self._mujoco_model: mujoco.MjModel | None = None  # 共享 MuJoCo 模型，build() 时设置
        self._states: list[_MinkEnvState] = []  # 逐环境 Mink 状态列表，初始为空

    def build(self, *, end_link_name: str) -> None:  # 创建共享 MuJoCo 模型与各环境状态
        """Create the shared MuJoCo model and per-env Mink states.

        Args:
            end_link_name: End-effector link name used by the backend.
        """  # 文档字符串（原样保留）
        self._end_link_name = str(end_link_name)  # 记录末端连杆名称
        self._mujoco_model = mujoco.MjModel.from_xml_path(self._model_path.as_posix())  # 将模型路径转为 POSIX 风格后加载 MuJoCo 模型
        self._states = [  # 为每个环境创建一个独立的 Mink 状态
            self._make_state(self._mujoco_model, self._end_link_name)  # 用共享模型与末端名称构造状态
            for _ in range(self.n_envs)  # 重复 n_envs 次
        ]  # 结束状态列表构造

    def reset(self, env_idx: torch.Tensor | Sequence[int] | None = None) -> None:  # 重置全部或指定环境的状态
        """Reset all or selected per-env Mink solver states.

        Args:
            env_idx: Environment indices to reset or sample. Defaults to None.
        """  # 文档字符串（原样保留）
        if self._mujoco_model is None or self._end_link_name is None:  # 若尚未 build()（模型或末端名缺失）
            self._states.clear()  # 清空状态列表
            return  # 直接返回，等待后续 build()

        if env_idx is None or len(self._states) != self.n_envs:  # 若未指定索引或状态数量与环境数不一致
            self._states = [  # 重建全部环境状态
                self._make_state(self._mujoco_model, self._end_link_name)  # 逐环境构造新状态
                for _ in range(self.n_envs)  # 重复 n_envs 次
            ]  # 结束状态列表重建
            return  # 完成后返回

        for index in self._env_indices(env_idx):  # 遍历需要重置的环境索引
            self._states[index] = self._make_state(  # 用新状态替换指定环境的状态
                self._mujoco_model,  # 共享 MuJoCo 模型
                self._end_link_name,  # 末端连杆名称
            )  # 结束单环境 _make_state 调用

    def _env_indices(self, env_idx: torch.Tensor | Sequence[int]) -> list[int]:  # 将环境索引输入规范为 Python 整数列表并校验范围
        indices = torch.as_tensor(env_idx, dtype=torch.long, device="cpu").view(-1)  # 转为 CPU 上的长整型一维张量
        if not ((indices >= 0) & (indices < self.n_envs)).all().item():  # 若存在越界索引
            raise ValueError(  # 抛出异常：索引越界
                f"{self.controller_name}: env_idx {indices.tolist()} out of range "  # 错误信息：列出实际索引
                f"[0, {self.n_envs}).",  # 给出合法范围
            )  # 结束 raise ValueError 调用
        return [int(index) for index in indices.tolist()]  # 转成 Python int 列表后返回

    def _normalize_solve_inputs(  # 将求解输入统一为二维张量并做批量一致性校验
        self,  # 实例自身
        *,  # 以下参数仅限关键字传入
        q_init: torch.Tensor,  # 初始完整关节配置
        pos_tgt: torch.Tensor,  # 目标位置（世界系，米）
        quat_tgt: torch.Tensor,  # 目标四元数（wxyz 顺序）
        posture_targets: torch.Tensor | None,  # 姿态回中目标，可为 None
        hold_mask: torch.Tensor | None,  # 需要保持位置的布尔掩码，可为 None
    ) -> tuple[  # 返回五个规范化后的张量
        torch.Tensor,  # 规范后的 q_init（二维）
        torch.Tensor,  # 规范后的 pos_tgt（二维）
        torch.Tensor,  # 规范后的 quat_tgt（二维）
        torch.Tensor | None,  # 规范后的 posture_targets（二维或 None）
        torch.Tensor | None,  # 规范后的 hold_mask（一维或 None）
    ]:  # 结束返回类型注解
        """Normalize solve inputs to consistent 2D torch tensors."""  # 文档字符串：把输入归一为一致的二维张量（原样保留）
        q_init_2d = q_init if q_init.ndim == 2 else q_init.view(1, -1)  # 一维输入视为单批，扩展为 (1, n)
        pos_tgt_2d = pos_tgt if pos_tgt.ndim == 2 else pos_tgt.view(1, -1)  # 位置同样扩展为二维
        quat_tgt_2d = quat_tgt if quat_tgt.ndim == 2 else quat_tgt.view(1, -1)  # 四元数同样扩展为二维

        batch_size = pos_tgt_2d.shape[0]  # 批量大小以目标位置的行数为准
        if q_init_2d.shape[0] != batch_size or quat_tgt_2d.shape[0] != batch_size:  # 若三者批次不一致
            raise ValueError(  # 抛出异常：批次不匹配
                f"{self.controller_name}: batch mismatch between q_init/pos/quat.",  # 错误信息说明 q_init/pos/quat 批次不一致
            )  # 结束 raise ValueError 调用

        posture_targets_2d: torch.Tensor | None = None  # 姿态回中目标的二维版本，默认 None
        if posture_targets is not None:  # 若提供了姿态回中目标
            posture_targets_2d = (  # 归一为二维张量
                posture_targets  # 已是二维则直接使用
                if posture_targets.ndim == 2  # 判断输入维数
                else posture_targets.view(1, -1)  # 一维则扩展为单批
            )  # 结束姿态回中目标条件表达式
            if posture_targets_2d.shape != q_init_2d.shape:  # 若形状与初始配置不一致
                raise ValueError(  # 抛出异常：形状必须匹配
                    f"{self.controller_name}: posture_targets must match q_init shape.",  # 错误信息说明需与 q_init 形状一致
                )  # 结束 raise ValueError 调用

        hold_mask_1d: torch.Tensor | None = None  # 保持掩码的一维版本，默认 None
        if hold_mask is not None:  # 若提供了保持掩码
            hold_mask_1d = hold_mask.reshape(-1)  # 展平为一维
            if hold_mask_1d.shape[0] != batch_size:  # 若长度与批次不一致
                raise ValueError(f"{self.controller_name}: hold_mask batch mismatch.")  # 报错：保持掩码批次不匹配

        return q_init_2d, pos_tgt_2d, quat_tgt_2d, posture_targets_2d, hold_mask_1d  # 返回全部规范化结果

    @staticmethod  # 静态方法：不依赖实例状态
    def _to_numpy_f64(x: torch.Tensor) -> np.ndarray:  # 将 torch 张量转为 float64 NumPy 数组
        """Convert a torch tensor to a float64 NumPy array without extra copies."""  # 文档字符串（原样保留）
        return x.detach().cpu().numpy().astype(np.float64, copy=False)  # 脱离计算图、搬到 CPU、转 NumPy 并避免多余拷贝

    def _solve_single_target(  # 对单个环境的目标执行求解并返回受控关节指令
        self,  # 实例自身
        *,  # 以下参数仅限关键字传入
        state: _MinkEnvState,  # 该环境的 Mink 状态
        q_init_row: torch.Tensor,  # 初始完整关节配置（单行）
        pos_tgt_row: torch.Tensor,  # 目标位置（世界系，米）
        rot_tgt_row: torch.Tensor,  # 目标旋转矩阵
        iterations: int,  # 最大迭代次数
        integration_dt: float,  # 积分时间步长（秒）
        posture_target_row: torch.Tensor | None,  # 姿态回中目标（单行），可为 None
        hold: bool,  # 是否保持当前位置（跳过求解）
    ) -> np.ndarray:  # 返回受控关节角的 float32 指令
        """Solve one env target and return the controlled joint command."""  # 文档字符串（原样保留）
        q_init_np = self._to_numpy_f64(q_init_row)  # 初始配置转为 NumPy float64
        q_ctrl_init = q_init_np[self.dofs_idx]  # 取出受控自由度的初始关节角

        if hold:  # 若该环境需要保持位置
            state.posture_target_q = (  # 更新姿态回中目标
                self._to_numpy_f64(posture_target_row)  # 有显式回中目标则使用之
                if posture_target_row is not None  # 判断是否提供了回中目标
                else q_init_np.copy()  # 否则以当前初始配置作为目标
            )  # 结束姿态回中目标条件表达式
            return np.asarray(q_ctrl_init, dtype=np.float32)  # 保持时直接返回当前受控关节角

        state.configuration.update(q=q_init_np)  # 用初始配置更新 Mink 配置对象
        target = self._target_from_rows(pos_tgt_row=pos_tgt_row, rot_tgt_row=rot_tgt_row)  # 由位置与旋转构造 SE3 目标
        state.position_task.set_target(target)  # 设置位置任务目标
        state.orientation_task.set_target(target)  # 设置姿态任务目标（同一 SE3）

        if posture_target_row is not None:  # 若显式提供姿态回中目标
            state.posture_target_q = self._to_numpy_f64(posture_target_row).copy()  # 转为 NumPy 并复制保存
        elif state.posture_target_q is None:  # 否则若尚未设置过回中目标
            state.posture_target_q = q_init_np.copy()  # 以当前配置作为回中目标
        state.posture_task.set_target(state.posture_target_q)  # 将回中目标设置到任务上

        try:  # 求解可能因数值问题失败，使用异常保护
            self._iterate_single_target(  # 迭代求解该目标
                state=state,  # 该环境状态
                iterations=iterations,  # 最大迭代次数
                integration_dt=integration_dt,  # 积分步长
            )  # 结束单目标迭代求解调用
            q_next_ctrl = state.configuration.q[self.dofs_idx].copy()  # 取求解后受控关节角并复制
        except (mink.MinkError, ValueError):  # 若 Mink 求解报错或数值异常
            q_next_ctrl = q_ctrl_init.copy()  # 回退为初始关节角

        return np.asarray(q_next_ctrl, dtype=np.float32)  # 以 float32 返回受控关节指令

    def _target_from_rows(  # 由单行位置与旋转矩阵构造 Mink 的 SE3 位姿
        self,  # 实例自身
        *,  # 以下参数仅限关键字传入
        pos_tgt_row: torch.Tensor,  # 目标位置（单行，世界系，米）
        rot_tgt_row: torch.Tensor,  # 目标旋转矩阵（3x3）
    ) -> mink.SE3:  # 返回 Mink 的 SE3 位姿对象
        return mink.SE3.from_rotation_and_translation(  # 由旋转与平移构造 SE3
            rotation=mink.SO3.from_matrix(self._to_numpy_f64(rot_tgt_row)),  # 旋转矩阵转 SO3 旋转
            translation=self._to_numpy_f64(pos_tgt_row),  # 平移向量转为 NumPy float64
        )  # 结束 SE3 构造

    def _iterate_single_target(  # 迭代执行 Mink 逆运动学直到收敛或达到次数上限
        self,  # 实例自身
        *,  # 以下参数仅限关键字传入
        state: _MinkEnvState,  # 该环境的 Mink 状态
        iterations: int,  # 最大迭代次数
        integration_dt: float,  # 每次积分的步长（秒）
    ) -> None:  # 无返回值，结果写在 state.configuration 中
        for _ in range(iterations):  # 最多迭代指定次数
            vel = mink.solve_ik(  # 求解一次 QP 得到关节速度
                state.configuration,  # 当前机器人配置
                state.tasks,  # 参与优化的任务序列
                integration_dt,  # 积分时间步长（影响速度与位移换算）
                solver=self.solver,  # QP 求解器名称
                damping=self.qp_damping,  # QP 阻尼系数
                limits=state.limits,  # 限位约束（配置/速度）
                constraints=state.constraints,  # 其他任务约束（如自由度冻结）
            )  # 结束 mink.solve_ik 调用
            state.configuration.integrate_inplace(vel, integration_dt)  # 用速度对配置做原地积分
            if self._target_reached(state):  # 若位置与姿态误差均已收敛
                break  # 提前结束迭代

    def _target_reached(self, state: _MinkEnvState) -> bool:  # 判断位置与姿态误差是否都在容差内
        pos_err = state.position_task.compute_error(state.configuration)  # 计算位置任务误差（6 维：平移在前）
        rot_err = state.orientation_task.compute_error(state.configuration)  # 计算姿态任务误差（6 维：旋转在后）
        return (  # 位置与旋转误差同时满足容差才算到达
            np.linalg.norm(pos_err[:3]) <= self.pos_tol  # 平移误差范数不超过位置容差（米）
            and np.linalg.norm(rot_err[3:]) <= self.rot_tol  # 旋转误差范数不超过旋转容差（弧度）
        )  # 结束到达判断表达式

    def solve_targets(  # 批量把任务空间目标解算为受控关节位置
        self,  # 实例自身
        *,  # 以下参数仅限关键字传入
        q_init: torch.Tensor,  # 初始完整实体关节配置
        pos_tgt: torch.Tensor,  # 目标位置（世界系，米）
        quat_tgt: torch.Tensor,  # 目标四元数（wxyz 顺序）
        iterations: int,  # 最大求解迭代次数
        integration_dt: float,  # 积分时间步长（秒）
        posture_targets: torch.Tensor | None = None,  # 姿态回中目标，默认 None
        hold_mask: torch.Tensor | None = None,  # 需要保持位置的环境掩码，默认 None
    ) -> torch.Tensor:  # 返回形状为 (批, 受控关节数) 的 float32 张量
        """Solve a batch of task-space targets into controlled joint positions.

        Args:
            q_init: Initial full-entity joint configuration.
            pos_tgt: Target positions in world-frame meters.
            quat_tgt: Target quaternions in WXYZ order.
            iterations: Maximum solver iterations.
            integration_dt: Integration time step in seconds.
            posture_targets: Posture targets used by the backend. Defaults to None.
            hold_mask: Boolean mask for environments that should hold position. Defaults to None.
        """  # 文档字符串（原样保留）
        if not self._states:  # 若尚未 build()（状态列表为空）
            raise RuntimeError(  # 抛出运行时错误：必须先用 build()
                f"{self.controller_name}: backend must be build()'d before use.",  # 错误信息：使用前需调用 build()
            )  # 结束 raise RuntimeError 调用
        if iterations <= 0:  # 若迭代次数非正
            raise ValueError(f"{self.controller_name}: iterations must be > 0.")  # 报错：迭代次数必须大于 0
        if not np.isfinite(integration_dt) or integration_dt <= 0.0:  # 若积分步长非有限或非正
            raise ValueError(f"{self.controller_name}: integration_dt must be > 0.")  # 报错：积分步长必须大于 0

        q_init_2d, pos_tgt_2d, quat_tgt_2d, posture_targets_2d, hold_mask_1d = (  # 归一化输入并解包为二维张量
            self._normalize_solve_inputs(  # 调用输入规范化函数
                q_init=q_init,  # 初始配置
                pos_tgt=pos_tgt,  # 目标位置
                quat_tgt=quat_tgt,  # 目标四元数
                posture_targets=posture_targets,  # 姿态回中目标
                hold_mask=hold_mask,  # 保持掩码
            )  # 结束 _normalize_solve_inputs 调用
        )  # 结束元组解包表达式

        rot_tgt = quat_to_rotmat_wxyz_torch(quat_tgt_2d).contiguous()  # 将目标四元数批量转为旋转矩阵并保证内存连续
        q_cmds: list[np.ndarray] = []  # 收集各环境的关节指令

        for env_id, state in enumerate(self._states[: pos_tgt_2d.shape[0]]):  # 逐个环境求解（数量取批次大小）
            q_cmds.append(  # 追加该环境的求解结果
                self._solve_single_target(  # 解算单个目标
                    state=state,  # 该环境的 Mink 状态
                    q_init_row=q_init_2d[env_id],  # 该环境的初始配置行
                    pos_tgt_row=pos_tgt_2d[env_id],  # 该环境的目标位置行
                    rot_tgt_row=rot_tgt[env_id],  # 该环境的目标旋转矩阵行
                    iterations=iterations,  # 最大迭代次数
                    integration_dt=integration_dt,  # 积分步长
                    posture_target_row=(  # 该环境的姿态回中目标
                        None  # 无全局回中目标时为 None
                        if posture_targets_2d is None  # 判断是否提供了回中目标
                        else posture_targets_2d[env_id]  # 否则取该环境对应的行
                    ),  # 结束姿态回中目标条件表达式
                    hold=(  # 该环境是否保持位置
                        False if hold_mask_1d is None else bool(hold_mask_1d[env_id])  # 无掩码取 False，否则读取布尔值
                    ),  # 结束保持掩码条件表达式
                ),  # 结束单环境 _solve_single_target 调用
            )  # 结束 q_cmds.append 调用

        return torch.as_tensor(  # 将指令堆叠为张量返回
            np.stack(q_cmds, axis=0),  # 沿批维堆叠各环境指令
            dtype=torch.float32,  # 输出为 float32
            device=self.device,  # 放到配置的计算设备
        ).contiguous()  # 保证返回张量内存连续

    def _make_state(self, model: mujoco.MjModel, end_link_name: str) -> _MinkEnvState:  # 为单个环境构造 Mink 状态对象
        freeze_dofs = [idx for idx in range(model.nv) if idx not in self.dofs_idx]  # 收集所有未被控制、需要冻结的自由度索引
        constraints: list[mink.Task] = []  # 初始化额外约束列表
        if freeze_dofs:  # 若存在需要冻结的自由度
            constraints.append(  # 添加自由度冻结任务
                mink.DofFreezingTask(model=model, dof_indices=freeze_dofs),  # 构造冻结指定自由度的任务
            )  # 结束 constraints.append 调用

        limits: list[mink.Limit] = [  # 初始化限位列表
            mink.ConfigurationLimit(  # 关节配置限位（软限位）
                model,  # MuJoCo 模型
                gain=self.configuration_limit_gain,  # 限位增益，控制限位作用强度
            ),  # 结束 ConfigurationLimit 构造
        ]  # 结束限位列表构造
        velocity_limits = self._build_velocity_limits(model)  # 构建速度限位（若配置了最大关节步长）
        if velocity_limits is not None:  # 若成功构建速度限位
            limits.append(velocity_limits)  # 将其加入限位列表

        configuration = mink.Configuration(model)  # 创建与该模型对应的 Mink 配置对象
        position_task = mink.FrameTask(  # 创建只关注位置的位置任务
            frame_name=end_link_name,  # 任务作用的末端连杆名
            frame_type=self.frame_type,  # 任务帧类型
            position_cost=self.position_cost,  # 位置代价
            orientation_cost=0.0,  # 姿态代价设为 0，只跟踪位置
            lm_damping=self.lm_damping,  # LM 阻尼
        )  # 结束位置任务构造
        orientation_task = mink.FrameTask(  # 创建只关注姿态的姿态任务
            frame_name=end_link_name,  # 任务作用的末端连杆名
            frame_type=self.frame_type,  # 任务帧类型
            position_cost=0.0,  # 位置代价设为 0，只跟踪姿态
            orientation_cost=self.orientation_cost,  # 姿态代价
            lm_damping=self.lm_damping,  # LM 阻尼
        )  # 结束姿态任务构造
        posture_task = mink.PostureTask(  # 创建姿态回中任务（把关节拉向参考姿态）
            model=model,  # MuJoCo 模型
            cost=self._resolve_posture_cost(model),  # 解析得到的逐自由度回中代价
        )  # 结束姿态回中任务构造
        damping_task = mink.DampingTask(model=model, cost=self.damping_cost)  # 创建阻尼任务，抑制过大关节速度
        return _MinkEnvState(  # 打包为环境状态对象返回
            configuration=configuration,  # Mink 配置
            position_task=position_task,  # 位置任务
            orientation_task=orientation_task,  # 姿态任务
            posture_task=posture_task,  # 姿态回中任务
            damping_task=damping_task,  # 阻尼任务
            limits=tuple(limits),  # 限位元组
            constraints=tuple(constraints),  # 约束元组
        )  # 结束环境状态构造

    def _resolve_posture_cost(self, model: mujoco.MjModel) -> np.ndarray:  # 解析逐自由度的姿态回中代价
        if self.posture_cost.size == model.nv:  # 若代价长度已等于模型自由度总数
            return self.posture_cost.copy()  # 直接返回其副本

        if self.posture_cost.size != 1:  # 若既非全长也非标量
            raise ValueError(  # 抛出异常：代价长度非法
                f"{self.controller_name}: posture_cost must be scalar or have length "  # 错误信息前缀：必须是标量
                "equal to model.nv.",  # 或长度等于 model.nv
            )  # 结束 raise ValueError 调用

        base_cost = float(  # 取标量代价（转为 float）
            np.asarray(self.posture_cost, dtype=np.float64).reshape(-1)[0],  # 转为 float64 数组并取第一个元素
        )  # 结束 float 转换
        cost = np.zeros((model.nv,), dtype=np.float64)  # 初始化长度为 model.nv 的全零代价
        cost[self.dofs_idx] = base_cost  # 仅给受控自由度赋基础代价

        registry_name = str(getattr(self.model.__class__, "_registry_name", "") or "")  # 读取模型类的注册名（缺失时为空串）
        if (  # 若为 Franka 系列且自由度足够做肩-肘-腕分段
            registry_name in {"franka", "franka_with_gripper", "franka_fr3"}  # 判断是否为 Franka 相关注册名
            and len(self.dofs_idx) >= 7  # 且至少有 7 个受控自由度
        ):  # 结束 Franka 分段条件判断
            shoulder_indices = self.dofs_idx[:3]  # 肩部三个关节索引
            elbow_idx = self.dofs_idx[3]  # 肘部关节索引
            wrist_indices = self.dofs_idx[4:7]  # 腕部三个关节索引
            cost[shoulder_indices] = np.maximum(cost[shoulder_indices], 1e-2)  # 肩部代价下限 1e-2
            cost[elbow_idx] = max(cost[elbow_idx], 5e-2)  # 肘部代价下限 5e-2
            cost[wrist_indices] = np.maximum(cost[wrist_indices], 2e-1)  # 腕部代价下限 2e-1（最柔顺）

        return cost  # 返回逐自由度姿态回中代价

    def _build_velocity_limits(  # 依据最大关节步长构建关节速度限位
        self,  # 实例自身
        model: mujoco.MjModel,  # MuJoCo 模型
    ) -> mink.VelocityLimit | None:  # 返回速度限位，未配置步长时返回 None
        if self.max_joint_step is None:  # 若未限制单次关节步长
            return None  # 不构建速度限位

        max_joint_velocity = self.max_joint_step / self.velocity_dt  # 由步长与积分步长换算最大关节速度（rad/s）
        velocities: dict[str, np.ndarray] = {}  # 关节名到速度上限数组的映射
        for jid in range(model.njnt):  # 遍历模型中的每个关节
            joint_type = int(model.jnt_type[jid])  # 读取关节类型编码
            if joint_type in (  # 若为自由关节或球关节（多自由度，不做步长限制）
                mujoco.mjtJoint.mjJNT_FREE,  # 自由关节类型
                mujoco.mjtJoint.mjJNT_BALL,  # 球关节类型
            ):  # 结束关节类型判断
                continue  # 跳过这些关节
            dof_adr = int(model.jnt_dofadr[jid])  # 取得该关节对应的自由度起始地址
            if dof_adr not in self.dofs_idx:  # 若该关节自由度不受控
                continue  # 跳过
            velocities[model.joint(jid).name] = np.array(  # 记录该关节的速度上限
                [max_joint_velocity],  # 上限值（单元素数组）
                dtype=np.float64,  # 使用 float64
            )  # 结束 np.array 构造

        if not velocities:  # 若没有任何受控单自由度关节
            return None  # 不构建速度限位
        return mink.VelocityLimit(model, velocities=velocities)  # 用关节速度上限构造 Mink 速度限位


__all__ = ["CostSpec", "MinkPoseBackend", "as_cost_array", "make_pose_backend"]  # 模块对外导出的公共名称
