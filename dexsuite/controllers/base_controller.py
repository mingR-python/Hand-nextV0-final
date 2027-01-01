"""Provide base classes and utilities for DexSuite controllers.

Controllers in DexSuite are lightweight wrappers that map an action tensor to
low-level simulator commands (position, velocity, or force) for a subset of a
robot's degrees of freedom (DoFs).

This module defines the Controller base class, which provides:

- Shape handling for single vs. batched environments.
- Optional gain and limit installation from the model.
- Convenience helpers for forward kinematics and inverse kinematics.

The controller API is intentionally small: environments and robots construct a
controller, call post_build once after the scene is built, and then call step at
each control cycle.
"""  # 中文释义：提供 DexSuite 控制器的基类与工具；控制器把动作张量映射到机器人部分自由度的底层仿真指令（位置/速度/力），并提供单/多环境形状处理、增益限位安装及正逆运动学辅助方法

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

import abc  # 抽象基类模块，用于定义抽象接口
from typing import TYPE_CHECKING, Any  # TYPE_CHECKING 用于仅类型检查的导入；Any 表示任意类型

import torch  # PyTorch 张量计算

from dexsuite.utils.globals import get_device, get_n_envs  # 导入全局设备与环境数量获取函数

if TYPE_CHECKING:  # 仅类型检查阶段生效，运行时不执行
    from collections.abc import Sequence  # 仅在类型检查时导入序列抽象基类，用于类型标注


class Controller(abc.ABC):  # 所有 DexSuite 控制器的抽象基类
    """Represent the shared interface for DexSuite robot controllers.

    A controller transforms an action vector into simulator commands applied to
    a subset of a robot's degrees of freedom (DoFs). Subclasses implement
    action_space and _apply_cmd.

    DexSuite supports vectorized environments. In a single environment actions
    may be unbatched `(D,)` tensors, while vectorized scenes use `(n_envs, D)`
    tensors. The associated model object must define `dof` and may define
    control DoF indices, gains, force ranges, home poses, and end-effector links.

    Attributes:
        entity: Simulator entity controlled by this controller.
        model: Robot component model associated with the entity.
        dofs_idx: Local DoF indices controlled by this controller.
        n_envs: Number of parallel environments in the scene.
        device: Torch device used for controller tensors.
        kp: Optional proportional gains (torch tensor on device).
        kv: Optional derivative gains (torch tensor on device).
        force_range: Optional symmetric force/torque limits.
        home_q: Optional home configuration for controlled DoFs.
    """  # 中文释义：DexSuite 机器人控制器的共享接口；把动作向量转换为作用于部分自由度的仿真指令，子类实现 action_space 与 _apply_cmd

    def __init__(  # 初始化控制器：读取受控自由度、设备、增益、限位与零位
        self,  # 控制器实例自身
        *,  # 其后的参数必须用关键字传入
        entity: Any,  # 要控制的仿真实体（Genesis 实体式 API）
        model: Any,  # 机器人组件模型
        **_: Any,  # 忽略的额外关键字参数（为前向兼容保留）
    ) -> None:  # 构造函数无返回值
        """Initialize the object.

        Args:
        entity: The simulation entity to control (Genesis entity-like API).
        model: The robot component model.
        _: Ignored extra keyword arguments (kept for forward compatibility).
        """  # 中文释义：初始化控制器对象，读取受控自由度、设备、增益、限位与零位配置
        self.entity = entity  # 保存仿真实体引用
        self.model = model  # 保存机器人模型引用

        control_dofs_index = getattr(self.model, "control_dofs_index", None)  # 尝试读取模型定义的受控自由度索引
        if control_dofs_index is None:  # 若模型未定义受控索引
            self.dofs_idx: list[int] = list(range(int(model.dof)))  # 默认使用全部自由度索引
        else:  # 否则使用模型定义的受控索引
            self.dofs_idx = list(control_dofs_index)  # 转为列表保存

        self.n_envs: int = get_n_envs()  # 读取场景并行环境数量
        self._batched: bool = self.n_envs > 1  # 环境数大于 1 时标记为批量（向量化）模式
        self.device: torch.device = get_device()  # 读取全局 torch 设备

        self.kp = self._load_control_param(getattr(model, "kp", None), "kp")  # 加载比例增益并切片到受控自由度
        self.kv = self._load_control_param(getattr(model, "kv", None), "kv")  # 加载微分增益并切片到受控自由度
        self.force_range = self._load_control_param(  # 加载力/力矩限位
            getattr(model, "force_range", None),  # 读取模型力范围属性
            "force_range",  # 参数名用于报错
        )  # 结束力/力矩限位加载

        home_q = getattr(self.model, "home_q", None)  # 读取模型的零位（home）配置
        self.home_q: torch.Tensor | None = (  # 将零位配置转为设备上的浮点张量
            torch.as_tensor(home_q, dtype=torch.float32, device=self.device)  # 转换为 float32 张量并放到设备
            .contiguous()  # 确保内存连续
            .view(-1)  # 展平为一维
            if home_q is not None  # 仅当零位配置存在时执行转换
            else None  # 否则置为 None
        )  # 结束 home_q 张量构造
        self._home_q_row: torch.Tensor | None = (  # 将零位配置转为 1×D 行向量
            self.home_q.view(1, -1).contiguous() if self.home_q is not None else None  # 存在则展平为一行，否则 None
        )  # 结束 home_q 行向量构造

    def _load_control_param(  # 加载控制器参数并切片到受控自由度
        self,  # 控制器实例自身
        value: Any,  # 待加载的参数值
        name: str,  # 参数名（用于报错）
    ) -> torch.Tensor | None:  # 返回设备上的张量，或未提供时返回 None
        """Load a controller parameter for the active DoF slice.

        Parameters can be provided either for the controlled DoFs only or for
        the full robot DoFs. Full-DoF vectors are sliced down to the
        controller's active DoFs.
        """  # 中文释义：加载控制器参数并切片到受控自由度；支持仅受控自由度或全自由度两种形式
        if value is None:  # 若参数未提供
            return None  # 直接返回 None

        tensor = torch.as_tensor(value, dtype=torch.float32, device=self.device)  # 转为设备上的 float32 张量
        tensor = tensor.reshape(-1).contiguous()  # 展平为一维并确保连续

        if tensor.numel() == 1 and self.dof > 1:  # 若为单标量且受控自由度大于 1
            return tensor.expand(self.dof).contiguous()  # 广播到所有受控自由度
        if tensor.numel() == self.dof:  # 若长度等于受控自由度数量
            return tensor  # 直接返回

        model_dof = getattr(self.model, "dof", None)  # 读取模型总自由度数量
        if model_dof is not None and tensor.numel() == int(model_dof):  # 若为全自由度向量
            return tensor[self.dofs_idx].contiguous()  # 切片出受控自由度部分

        raise ValueError(  # 否则抛出数值错误
            f"{name} length {tensor.numel()} does not match controlled DoFs "  # 错误消息：长度不符
            f"{self.dof} or model DoFs {model_dof}.",  # 提示期望的受控/模型自由度数量
        )  # 结束 ValueError 构造

    @property  # 将 dof 暴露为只读属性
    def dof(self) -> int:  # 计算受控自由度数量
        """Return the number of controlled degrees of freedom."""  # 中文释义：返回受控自由度数量
        return len(self.dofs_idx)  # 返回受控自由度索引列表长度

    def _expect_2d(self, x: torch.Tensor, cols: int) -> torch.Tensor:  # 校验并统一输入张量为 2D
        """Validate and reshape an input tensor to 2D (batch, cols).

        Args:
            x: Input tensor, either 1D (cols,) (single env) or 2D (n_envs, cols) (batched envs).
            cols: Expected size of the last dimension.

        Returns:
            A 2D tensor of shape (1, cols) (single env) or (n_envs, cols)
            (batched envs).

        Raises:
            TypeError: If x is not a torch tensor.
            ValueError: If the tensor has the wrong rank or shape.
        """  # 中文释义：校验输入张量并统一转为 2D (batch, cols) 形状
        if not torch.is_tensor(x):  # 若输入不是 torch 张量
            raise TypeError("Input must be a torch.Tensor.")  # 抛出类型错误
        if x.ndim == 1:  # 若为一维张量（单环境）
            if self.n_envs != 1:  # 若实际为批量模式
                raise ValueError(  # 抛出数值错误
                    f"Expected input shape ({self.n_envs}, {cols}) in batched mode; "  # 错误消息：批量模式下应为一维
                    f"got 1D tensor.",  # 提示实际得到一维张量
                )  # 结束 ValueError 构造
            if x.numel() != cols:  # 若元素个数不等于列数
                raise ValueError(f"Expected input length {cols}, got {x.numel()}.")  # 抛出长度错误
            return x.view(1, cols)  # 增加批次维返回 (1, cols)
        if x.ndim == 2:  # 若为二维张量（批量环境）
            if x.shape[0] != self.n_envs or x.shape[1] != cols:  # 若批次或列数不符
                raise ValueError(  # 抛出数值错误
                    f"Expected input shape ({self.n_envs}, {cols}), "  # 错误消息：期望形状
                    f"got {tuple(x.shape)}.",  # 提示实际形状
                )  # 结束 ValueError 构造
            return x  # 校验通过原样返回
        raise ValueError("Input must be 1D or 2D.")  # 否则（维度不合法）抛出错误

    def _to_entity_shape(self, x2d: torch.Tensor) -> torch.Tensor:  # 转为 Genesis 期望的张量形状
        """Convert a batched tensor to the shape expected by Genesis.

        Genesis APIs generally expect (D,) for single-env scenes and (n_envs, D)
        for batched scenes. This helper performs that squeeze when n_envs == 1.
        """  # 中文释义：将批量张量转换为 Genesis 期望的形状；单环境时压缩掉批次维
        return x2d[0] if not self._batched else x2d  # 非批量模式取首行，否则原样返回

    def _get_end_effector_link(self) -> Any:  # 获取模型指定的末端执行器连杆句柄
        """Return the end-effector link handle defined by model.end_link."""  # 中文释义：返回模型 end_link 定义的末端执行器连杆句柄
        link_name = getattr(self.model, "end_link", None)  # 读取模型定义的末端连杆名
        if not link_name:  # 若未定义末端连杆名
            raise ValueError("model must define end_link.")  # 抛出错误
        return self.entity.get_link(link_name)  # 从实体按名称获取连杆句柄

    def _fk_pos_quat_2d(self, link_idx_local: int) -> tuple[torch.Tensor, torch.Tensor]:  # 对单个连杆做正运动学
        """Compute forward kinematics for a single link and return batched outputs.

        Args:
            link_idx_local: Link index local to the simulation entity.

        Returns:
            Tuple (pos, quat) where pos has shape (N, 3) and quat has shape
            (N, 4) in wxyz convention, with N == n_envs for batched environments
            and N == 1 otherwise.
        """  # 中文释义：对单个连杆计算正运动学并返回批量输出 (pos, quat)
        qpos = self.entity.get_dofs_position()  # 读取实体当前关节位置
        if self._batched and qpos.ndim == 1:  # 若为批量模式但位置为一维
            qpos = qpos.unsqueeze(0).expand(self.n_envs, -1)  # 扩展为 (n_envs, D) 并广播
        qpos = qpos.contiguous()  # 确保内存连续

        pos, quat = self.entity.forward_kinematics(  # 调用正运动学
            qpos=qpos,  # 传入关节位置
            links_idx_local=[link_idx_local],  # 指定目标连杆索引
        )  # 结束正运动学调用
        pos = pos.reshape(-1, 3).to(self.device).contiguous()  # 位置展平为 (N, 3) 并移到设备
        quat = quat.reshape(-1, 4).to(self.device).contiguous()  # 四元数展平为 (N, 4) 并移到设备
        return pos, quat  # 返回位置与四元数

    @staticmethod  # 静态方法，不依赖实例状态
    def _reduce_bounds_1d(  # 将批量自由度边界归约为 1D
        lo: torch.Tensor,  # 下界张量
        hi: torch.Tensor,  # 上界张量
    ) -> tuple[torch.Tensor, torch.Tensor]:  # 返回归约后的 (下界, 上界)
        """Reduce batched DoF bounds to 1D bounds.

        Some Genesis APIs return per-env bounds with shape (N, D). This helper
        reduces them to 1D bounds with shape (D,) using min and max across
        environments.
        """  # 中文释义：将批量自由度边界归约为 1D 边界（跨环境取最小/最大）
        if lo.ndim == 2:  # 若下界为二维 (N, D)
            lo = lo.min(dim=0).values  # 沿环境维取最小值
        if hi.ndim == 2:  # 若上界为二维 (N, D)
            hi = hi.max(dim=0).values  # 沿环境维取最大值
        return lo, hi  # 返回归约后的下界与上界

    def _env_indices(  # 规范化可选的环境索引
        self,  # 控制器实例自身
        env_idx: torch.Tensor | Sequence[int] | None,  # 可选的环境索引
    ) -> torch.Tensor | None:  # 返回规范化后的索引张量或 None
        """Normalize optional environment indices for controller state tensors."""  # 中文释义：规范化可选环境索引，用于控制器状态张量
        if env_idx is None:  # 若未提供索引
            return None  # 返回 None
        indices = torch.as_tensor(env_idx, dtype=torch.long, device=self.device).view(  # 转为设备上的长整型张量并展平
            -1  # 展平为一维
        )  # 结束索引张量构造
        if not ((indices >= 0) & (indices < self.n_envs)).all().item():  # 检查索引是否在合法范围内
            raise ValueError(  # 越界则抛出错误
                f"env_idx {indices.detach().cpu().tolist()} out of range "  # 错误消息：附带越界索引
                f"[0, {self.n_envs}).",  # 提示合法范围
            )  # 结束 ValueError 构造
        return indices  # 返回规范化后的索引张量

    def post_build(self) -> None:  # 场景构建后完成控制器构造
        """Finalize controller construction after the scene is built.

        Subclasses may override this to fetch simulator-derived limits or cache
        handles. The base implementation installs runtime PD gains/limits onto
        the simulator entity (if provided by the model).
        """  # 中文释义：场景构建后完成控制器构造；基类默认安装运行时 PD 增益与限位
        self.install_runtime_gains()  # 安装运行时增益与限位

    def reset(self, env_idx: torch.Tensor | Sequence[int] | None = None) -> None:  # 重置控制器内部状态
        """Reset any controller-internal state.

        Most controllers are stateless and do not need to override this hook.
        Controllers with internal solver caches or reference targets can
        override it and robot reset paths will call it.

        Args:
            env_idx: Optional subset of environment indices to reset.
        """  # 中文释义：重置控制器内部状态；大多数控制器无状态无需覆写
        del env_idx  # 显式丢弃未使用的 env_idx 参数

    def install_runtime_gains(self) -> None:  # 在仿真实体上安装 PD 增益与力限位
        """Install PD gains and force limits on the simulation entity.

        This is a best-effort operation: if the model does not define a given
        attribute (kp, kv, force_range), that part is skipped.
        """  # 中文释义：在仿真实体上安装 PD 增益与力限位；未定义的属性则跳过
        if self.kp is not None:  # 若定义了比例增益
            self.entity.set_dofs_kp(self.kp, self.dofs_idx)  # 设置受控自由度的比例增益
        if self.kv is not None:  # 若定义了微分增益
            self.entity.set_dofs_kv(self.kv, self.dofs_idx)  # 设置受控自由度的微分增益
        if self.force_range is not None:  # 若定义了力范围
            lo = -self.force_range  # 下界取力范围的负值
            hi = self.force_range  # 上界取力范围本身
            self.entity.set_dofs_force_range(lo, hi, self.dofs_idx)  # 设置受控自由度的力/力矩限位

    def _set_home_position_state_only(  # 仅重置受控关节状态到零位
        self,  # 控制器实例自身
        env_idx: torch.Tensor | None = None,  # 可选环境索引
    ) -> None:  # 无返回值
        """Reset controlled joints to the model's home configuration.

        If the model does not define home_q, this method uses zeros for the
        controlled degrees of freedom.

        Broadcasting rules:

        - If home_q contains one scalar and the controller drives multiple DoFs,
          it is broadcast to all controlled DoFs.
        - Otherwise, home_q must match the number of controlled DoFs.

        Genesis expects a 1D position vector when n_envs == 1 and env_idx is
        None, so this method squeezes the leading batch dimension in that case.

        Args:
            env_idx: Optional subset of environment indices to reset.

        Raises:
            ValueError: If home_q is defined but does not match the number of
                controlled DoFs.
        """  # 中文释义：仅重置受控关节状态到零位配置；未定义零位时用零填充，支持标量广播与单环境压缩
        ctrl_dof = len(self.dofs_idx)  # 受控自由度数量
        if self.home_q is None:  # 若未定义零位配置
            q_row = torch.zeros((1, ctrl_dof), dtype=torch.float32, device=self.device)  # 用零填充一行 (1, D)
        else:  # 否则使用零位配置
            q = self.home_q.reshape(-1)  # 展平零位配置
            if q.numel() == 1 and ctrl_dof > 1:  # 若为单标量且受控自由度大于 1
                q = q.expand(ctrl_dof)  # 广播到全部受控自由度
            if q.numel() != ctrl_dof:  # 若长度仍不等于受控自由度数量
                raise ValueError(  # 抛出错误
                    f"home_q length {q.numel()} != controlled DoFs {ctrl_dof}.",  # 错误消息：长度不符
                )  # 结束 ValueError 构造
            q_row = q.view(1, ctrl_dof)  # 转为一行 (1, D)

        n_reset = env_idx.numel() if env_idx is not None else self.n_envs  # 需要重置的环境数量
        q_target = q_row.repeat(n_reset, 1).contiguous()  # 重复零位行到每个待重置环境
        if self.n_envs == 1 and env_idx is None:  # 单环境且未指定索引
            pos_to_set = q_target.squeeze(0)  # 压缩批次维为 (D,)
        else:  # 否则保留批量形状
            pos_to_set = q_target  # 使用批量形状 (N, D)

        self.entity.set_dofs_position(  # 设置实体关节位置
            pos_to_set,  # 目标位置
            dofs_idx_local=self.dofs_idx,  # 受控自由度索引
            envs_idx=env_idx,  # 环境索引
            zero_velocity=True,  # 同时将速度清零
        )  # 结束 set_dofs_position 调用

    def set_home_position(self, env_idx: torch.Tensor | None = None) -> None:  # 重置关节并下达零位指令
        """Reset controlled joints and command the home configuration.

                Most public controllers keep the simulator's position target aligned
                with the reset state. Pose controllers using the Genesis internal
                backend call _set_home_position_state_only directly to preserve that
                backend's state-only reset behavior.

        Args:
            env_idx: Environment indices to reset or sample. Defaults to None.
        """  # 中文释义：重置受控关节并下达零位配置指令；同时保持位置目标与重置状态一致
        self._set_home_position_state_only(env_idx=env_idx)  # 先仅重置状态到零位

        ctrl_dof = len(self.dofs_idx)  # 受控自由度数量
        if self.home_q is None:  # 若未定义零位配置
            q_row = torch.zeros((1, ctrl_dof), dtype=torch.float32, device=self.device)  # 用零填充一行
        else:  # 否则使用零位配置
            q = self.home_q.reshape(-1)  # 展平零位配置
            if q.numel() == 1 and ctrl_dof > 1:  # 若为单标量且受控自由度大于 1
                q = q.expand(ctrl_dof)  # 广播到全部受控自由度
            if q.numel() != ctrl_dof:  # 若长度不等于受控自由度数量
                raise ValueError(  # 抛出错误
                    f"home_q length {q.numel()} != controlled DoFs {ctrl_dof}.",  # 错误消息：长度不符
                )  # 结束 ValueError 构造
            q_row = q.view(1, ctrl_dof)  # 转为一行 (1, D)

        n_reset = env_idx.numel() if env_idx is not None else self.n_envs  # 待重置环境数量
        q_target = q_row.repeat(n_reset, 1).contiguous()  # 重复零位行到每个待重置环境
        if self.n_envs == 1 and env_idx is None:  # 单环境且未指定索引
            pos_to_set = q_target.squeeze(0)  # 压缩批次维为 (D,)
        else:  # 否则保留批量形状
            pos_to_set = q_target  # 使用批量形状 (N, D)

        self.entity.control_dofs_position(  # 下达位置控制指令到实体
            pos_to_set,  # 目标位置
            dofs_idx_local=self.dofs_idx,  # 受控自由度索引
            envs_idx=env_idx,  # 环境索引
        )  # 结束位置控制调用

    def _full_qpos_template(self, batch: int) -> torch.Tensor:  # 返回全自由度关节位置模板
        """Return a full-DoF joint-position template.

        Args:
            batch: Batch size to match the IK target batch.

        Returns:
            A contiguous clone of the entity's joint positions with shape
            (batch, dof_total).
        """  # 中文释义：返回全自由度关节位置模板，形状 (batch, dof_total)
        qpos = self.entity.get_dofs_position()  # 读取实体当前关节位置
        if qpos.ndim == 1:  # 若为一维
            qpos = qpos.unsqueeze(0)  # 增加批次维
        if qpos.shape[0] != batch:  # 若批次大小不匹配目标批次
            qpos = qpos.expand(batch, -1)  # 广播到目标批次
        return qpos.to(self.device).contiguous().clone()  # 移到设备、确保连续并克隆返回

    def _control_position(self, target: torch.Tensor) -> None:  # 向实体发送关节位置指令
        """Send a joint position command to the entity.

        Args:
            target: Desired joint positions for the controlled DoFs, shaped (D,) or (n_envs, D).
        """  # 中文释义：向实体发送关节位置指令
        target = self._expect_2d(target, self.dof)  # 校验并转为 2D 形状
        self.entity.control_dofs_position(self._to_entity_shape(target), self.dofs_idx)  # 以实体期望形状下达位置指令

    def _control_velocity(self, velocity: torch.Tensor) -> None:  # 向实体发送关节速度指令
        """Send a joint velocity command to the entity.

        Args:
            velocity: Desired joint velocities for the controlled DoFs, shaped (D,) or (n_envs, D).
        """  # 中文释义：向实体发送关节速度指令
        velocity = self._expect_2d(velocity, self.dof)  # 校验并转为 2D 形状
        self.entity.control_dofs_velocity(  # 以实体期望形状下达速度指令
            self._to_entity_shape(velocity),  # 转为实体期望形状
            self.dofs_idx,  # 受控自由度索引
        )  # 结束速度控制调用

    def _control_force(self, force_2d: torch.Tensor) -> None:  # 向实体发送关节力/力矩指令
        """Send a joint force/torque command to the entity.

        Args:
            force_2d: Desired forces/torques for the controlled DoFs, shaped (D,) or (n_envs, D).
        """  # 中文释义：向实体发送关节力/力矩指令
        tau = self._expect_2d(force_2d, self.dof)  # 校验并转为 2D 形状
        self.entity.control_dofs_force(self._to_entity_shape(tau), self.dofs_idx)  # 以实体期望形状下达力指令

    @abc.abstractmethod  # 声明为抽象方法，子类必须实现
    def action_space(self) -> Any:  # 返回控制器的动作空间
        """Return this controller's action space.

        Returns:
            A Gymnasium spaces.Box describing the action bounds and shape.
        """  # 中文释义：返回控制器的动作空间（抽象方法，由子类实现）

    @torch.no_grad()  # 关闭梯度计算，控制指令无需反向传播
    def step(self, action: torch.Tensor) -> None:  # 应用一次控制动作
        """Apply a control action.

        Subclasses implement `_apply_cmd` and can assume the command follows
        the shape conventions enforced by `_expect_2d`.

        Args:
            action: Action tensor with shape (D,) (single env) or (n_envs, D) (batched envs).
        """  # 中文释义：应用控制动作；在 no_grad 上下文中调用子类的 _apply_cmd
        self._apply_cmd(action)  # 调用子类实现的动作应用逻辑

    @abc.abstractmethod  # 声明为抽象方法，子类必须实现
    def _apply_cmd(self, vec: torch.Tensor) -> None:  # 应用处理后的控制指令向量
        """Apply the processed control command vector.

        Args:
            vec: Action tensor, either (D,) or (n_envs, D) depending on the scene configuration.
        """  # 中文释义：应用处理后的控制指令向量（抽象方法，由子类实现）
