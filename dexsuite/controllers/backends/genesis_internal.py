"""Provide the Genesis internal IK backend for pose controllers."""  # 中文释义：为位姿控制器提供 Genesis 内部 IK 后端

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

import math  # 数学函数库，用于 isfinite 判断
from typing import TYPE_CHECKING, Any  # TYPE_CHECKING 用于仅类型检查的导入；Any 表示任意类型

import torch  # PyTorch 张量计算

from dexsuite.utils.orientation_utils import (  # 从方向工具导入四元数运算
    quat_mul_wxyz_torch,  # 四元数乘法
    quat_normalize_torch,  # 四元数归一化
    rpy_to_quat_wxyz_torch,  # RPY 欧拉角转 wxyz 四元数
)  # 结束方向工具导入

if TYPE_CHECKING:  # 仅类型检查阶段生效，运行时不执行
    from collections.abc import Sequence  # 仅在类型检查时导入序列抽象基类，用于类型标注


def _validate_ik_config(  # 校验 IK 求解配置项
    *,  # 其后的参数必须用关键字传入
    controller_name: str,  # 控制器名（用于报错消息）
    ik_max_iters: int | None,  # 最大 IK 迭代次数
    ik_damping: float | None,  # IK 阻尼值
    ik_max_step: float | None,  # 每次 IK 求解的最大关节步长
) -> None:  # 无返回值，校验失败时抛异常
    if ik_max_iters is not None and not (  # 若提供了最大迭代次数但非法
        isinstance(ik_max_iters, int) and ik_max_iters > 0  # 必须是正整数
    ):  # 结束最大迭代次数合法性判断
        raise ValueError(  # 抛出数值错误
            f"{controller_name}: ik_max_iters must be > 0 int; "  # 错误消息：须为正整数
            f"got {ik_max_iters!r}.",  # 附带实际值
        )  # 结束 ValueError 构造
    if ik_damping is not None and not (  # 若提供了 IK 阻尼但非法
        isinstance(ik_damping, int | float)  # 必须是整数或浮点数
        and math.isfinite(float(ik_damping))  # 必须为有限值
        and ik_damping >= 0.0  # 必须非负
    ):  # 结束 IK 阻尼合法性判断
        raise ValueError(  # 抛出数值错误
            f"{controller_name}: ik_damping must be >= 0, got {ik_damping!r}.",  # 错误消息：须非负
        )  # 结束 ValueError 构造
    if ik_max_step is not None and not (  # 若提供了最大步长但非法
        isinstance(ik_max_step, int | float)  # 必须是整数或浮点数
        and math.isfinite(float(ik_max_step))  # 必须为有限值
        and ik_max_step > 0.0  # 必须为正
    ):  # 结束最大步长合法性判断
        raise ValueError(  # 抛出数值错误
            f"{controller_name}: ik_max_step must be > 0 or None, "  # 错误消息：须为正或 None
            f"got {ik_max_step!r}.",  # 附带实际值
        )  # 结束 ValueError 构造


def make_pose_backend(  # 根据控制器配置构建内部 IK 位姿后端
    *,  # 其后的参数必须用关键字传入
    controller_name: str,  # 控制器名（用于报错消息）
    entity: Any,  # 控制器或后端使用的 Genesis 实体
    dofs_idx: list[int],  # 实体中受控自由度的索引
    n_envs: int,  # 并行环境数量
    device: torch.device,  # 张量使用的 torch 设备
    home_q: torch.Tensor | None = None,  # 受控自由度的零位配置，默认 None
    ik_max_iters: int | None = None,  # 最大 IK 迭代次数，默认 None
    ik_damping: float | None = None,  # IK 阻尼值，默认 None
    ik_max_step: float | None = None,  # 每次 IK 求解的最大关节步长，默认 None
) -> GenesisInternalPoseBackend:  # 返回内部位姿后端实例
    """Build a Genesis internal IK pose backend from controller config.

    Args:
        controller_name: Controller name used in validation error messages.
        entity: Genesis entity used by the controller or backend.
        dofs_idx: Controlled DoF indices in the entity.
        n_envs: Number of parallel environments.
        device: Torch device used for tensors.
        home_q: Home joint configuration for controlled DoFs. Defaults to None.
        ik_max_iters: Maximum IK iterations. Defaults to None.
        ik_damping: IK damping value. Defaults to None.
        ik_max_step: Maximum joint step per IK solve. Defaults to None.
    """  # 中文释义：根据控制器配置构建 Genesis 内部 IK 位姿后端
    return GenesisInternalPoseBackend(  # 实例化并返回内部后端
        controller_name=controller_name,  # 传入控制器名
        entity=entity,  # 传入实体
        dofs_idx=dofs_idx,  # 传入受控自由度索引
        n_envs=n_envs,  # 传入环境数量
        device=device,  # 传入设备
        home_q=home_q,  # 传入零位配置
        ik_max_iters=ik_max_iters,  # 传入最大迭代次数
        ik_damping=ik_damping,  # 传入 IK 阻尼
        ik_max_step=ik_max_step,  # 传入最大步长
    )  # 结束后端实例构造


class GenesisInternalPoseBackend:  # Genesis 内部 IK 位姿后端类
    """Pose backend backed by ``entity.inverse_kinematics``."""  # 中文释义：基于 entity.inverse_kinematics 的位姿后端

    def __init__(  # 初始化内部 IK 位姿后端
        self,  # 后端实例自身
        *,  # 其后的参数必须用关键字传入
        controller_name: str,  # 控制器名（用于报错消息）
        entity: Any,  # 用于逆运动学的 Genesis 实体
        dofs_idx: list[int],  # 实体中受控自由度的索引
        n_envs: int,  # 并行环境数量
        device: torch.device,  # 张量使用的 torch 设备
        home_q: torch.Tensor | None = None,  # 受控自由度的零位配置
        ik_max_iters: int | None = None,  # 最大 IK 迭代次数
        ik_damping: float | None = None,  # Genesis IK 求解器使用的阻尼
        ik_max_step: float | None = None,  # 每次 IK 求解的最大关节步长
    ) -> None:  # 构造函数无返回值
        """Initialize the object.

        Args:
        controller_name: Controller name used in validation error messages.
        entity: Genesis entity used for inverse kinematics.
        dofs_idx: Controlled DoF indices in the entity.
        n_envs: Number of parallel environments.
        device: Torch device used for tensors.
        home_q: Home joint configuration for controlled DoFs, or `None`.
        ik_max_iters: Maximum IK iterations. Defaults to None.
        ik_damping: Damping used by the Genesis IK solver. Defaults to None.
        ik_max_step: Maximum joint step per IK solve. Defaults to None.
        """  # 中文释义：初始化内部后端对象；校验 IK 配置并保存各参数
        _validate_ik_config(  # 校验 IK 配置项
            controller_name=controller_name,  # 传入控制器名
            ik_max_iters=ik_max_iters,  # 传入最大迭代次数
            ik_damping=ik_damping,  # 传入阻尼
            ik_max_step=ik_max_step,  # 传入最大步长
        )  # 结束 IK 配置校验调用

        self.controller_name = controller_name  # 保存控制器名
        self.entity = entity  # 保存实体引用
        self.dofs_idx = list(dofs_idx)  # 复制受控自由度索引列表
        self.n_envs = int(n_envs)  # 保存环境数量
        self.device = device  # 保存设备
        self.ik_max_iters = None if ik_max_iters is None else int(ik_max_iters)  # 保存最大迭代次数（可空）
        self.ik_damping = None if ik_damping is None else float(ik_damping)  # 保存阻尼（可空）
        self.ik_max_step = None if ik_max_step is None else float(ik_max_step)  # 保存最大步长（可空）
        self._batched = self.n_envs > 1  # 环境数大于 1 时标记为批量模式
        self._link = None  # 初始化末端连杆缓存
        self._home_q_row: torch.Tensor | None = (  # 将零位配置转为 1×D 行向量
            torch.as_tensor(home_q, dtype=torch.float32, device=self.device)  # 转 float32 张量并放到设备
            .contiguous()  # 确保内存连续
            .view(1, -1)  # 展平为一行
            if home_q is not None  # 仅当零位配置存在时执行
            else None  # 否则置为 None
        )  # 结束零位行向量构造

    @property  # 将 dof 暴露为只读属性
    def dof(self) -> int:  # 计算受控自由度数量
        """Return the number of controlled DoFs."""  # 中文释义：返回受控自由度数量
        return len(self.dofs_idx)  # 返回受控自由度索引列表长度

    def build(self, *, end_link_name: str) -> None:  # 缓存 IK 使用的末端连杆
        """Cache the end-effector link used by Genesis IK.

        Args:
            end_link_name: End-effector link name used by the backend.
        """  # 中文释义：缓存 Genesis IK 使用的末端执行器连杆
        self._link = self.entity.get_link(end_link_name)  # 按名称获取并缓存末端连杆

    def reset(self, env_idx: torch.Tensor | Sequence[int] | None = None) -> None:  # 无状态，重置为空操作
        """Reset no solver state because Genesis IK is stateless.

        Args:
            env_idx: Environment indices to reset. Defaults to None.
        """  # 中文释义：无需重置求解器状态，因为 Genesis IK 是无状态的
        del env_idx  # 显式丢弃未使用的 env_idx 参数

    def _expect_2d(self, x: torch.Tensor, cols: int) -> torch.Tensor:  # 校验并统一输入张量为 2D
        if not torch.is_tensor(x):  # 若输入不是 torch 张量
            raise TypeError("Input must be a torch.Tensor.")  # 抛出类型错误
        if x.ndim == 1:  # 若为一维张量（单环境）
            if self.n_envs != 1:  # 若实际为批量模式
                raise ValueError(  # 抛出数值错误
                    f"Expected input shape ({self.n_envs}, {cols}) in batched mode; "  # 错误消息：批量模式下应为一维
                    "got 1D tensor.",  # 提示实际得到一维张量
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
        return x2d[0] if not self._batched else x2d  # 非批量模式取首行，否则原样返回

    def _full_qpos_template(self, batch: int) -> torch.Tensor:  # 返回全自由度关节位置模板
        qpos = self.entity.get_dofs_position()  # 读取实体当前关节位置
        if qpos.ndim == 1:  # 若为一维
            qpos = qpos.unsqueeze(0)  # 增加批次维
        if qpos.shape[0] != batch:  # 若批次大小不匹配目标批次
            qpos = qpos.expand(batch, -1)  # 广播到目标批次
        return qpos.to(self.device).contiguous().clone()  # 移到设备、确保连续并克隆返回

    def _q_to_ctrl(self, q: torch.Tensor) -> torch.Tensor:  # 从全自由度中切片出受控自由度
        if q.shape[-1] == self.dof:  # 若最后一维已等于受控自由度数量
            return q  # 直接返回
        return q[..., self.dofs_idx]  # 否则按受控索引切片

    def _resolve_full_init_qpos(  # 解析出全自由度初始关节配置
        self,  # 后端实例自身
        init_qpos: torch.Tensor | None,  # 初始全实体关节配置
        *,  # 其后的参数必须用关键字传入
        batch: int,  # 批次大小
    ) -> torch.Tensor:  # 返回全自由度初始配置张量
        full_init_qpos = self._full_qpos_template(batch)  # 取全自由度关节位置模板
        if init_qpos is None:  # 若未提供初始配置
            if self._home_q_row is not None:  # 若提供了零位配置
                full_init_qpos[:, self.dofs_idx] = self._home_q_row.expand(batch, -1)  # 用零位填充受控自由度
            return full_init_qpos  # 返回模板

        seed = init_qpos if init_qpos.ndim == 2 else init_qpos.view(1, -1)  # 将初始配置规范化为 2D
        seed = self._expand_seed_batch(seed, batch=batch)  # 扩展种子到目标批次
        if seed.shape[-1] == full_init_qpos.shape[-1]:  # 若种子为全自由度
            return seed.contiguous()  # 直接返回
        if seed.shape[-1] == len(self.dofs_idx):  # 若种子仅为受控自由度
            full_init_qpos[:, self.dofs_idx] = seed.contiguous()  # 写入模板的受控自由度
            return full_init_qpos  # 返回模板
        raise ValueError(  # 否则抛出错误
            "init_qpos must match either full entity DoFs or controlled DoFs.",  # 错误消息：须匹配全或受控自由度
        )  # 结束 ValueError 构造

    @staticmethod  # 静态方法，不依赖实例状态
    def _expand_seed_batch(seed: torch.Tensor, *, batch: int) -> torch.Tensor:  # 将种子批次扩展到目标批次
        if seed.shape[0] == batch:  # 若种子批次已匹配
            return seed  # 直接返回
        if seed.shape[0] == 1:  # 若种子批次为 1
            return seed.expand(batch, -1)  # 广播到目标批次
        raise ValueError(  # 否则抛出错误
            f"init_qpos batch dim must be 1 or {batch}; got {seed.shape[0]}.",  # 错误消息：批次须为 1 或目标值
        )  # 结束 ValueError 构造

    def _ik_kwargs(self) -> dict[str, object]:  # 组装 IK 求解关键字参数
        ik_kw: dict[str, object] = {}  # 初始化 IK 关键字参数字典
        if self.ik_max_iters is not None:  # 若设置了最大迭代次数
            ik_kw["max_solver_iters"] = self.ik_max_iters  # 写入 max_solver_iters
        if self.ik_damping is not None:  # 若设置了阻尼
            ik_kw["damping"] = self.ik_damping  # 写入 damping
        if self.ik_max_step is not None:  # 若设置了最大步长
            ik_kw["max_step_size"] = self.ik_max_step  # 写入 max_step_size
        return ik_kw  # 返回 IK 关键字参数字典

    def _ik(  # 求解 Genesis IK 并返回全机器人 qpos
        self,  # 后端实例自身
        *,  # 其后的参数必须用关键字传入
        link: Any,  # 目标连杆
        pos: torch.Tensor,  # 目标位置
        quat: torch.Tensor,  # 目标四元数
        init_qpos: torch.Tensor | None = None,  # 初始关节配置
        envs_idx: torch.Tensor | None = None,  # 环境索引
        restrict_to_control_dofs: bool = False,  # 是否限制为受控自由度
        **kw: Any,  # 额外 IK 关键字参数
    ) -> torch.Tensor:  # 返回全机器人关节位置
        """Solve Genesis IK from a full-robot seed and return full-robot qpos."""  # 中文释义：从全机器人种子求解 Genesis IK 并返回全机器人 qpos
        p = self._expect_2d(pos, 3)  # 校验位置为 (N, 3)
        q = self._expect_2d(quat, 4)  # 校验四元数为 (N, 4)

        batch = p.shape[0]  # 取批次大小
        full_init_qpos = self._resolve_full_init_qpos(init_qpos, batch=batch)  # 解析出全自由度初始配置

        ik_args: dict[str, Any] = {  # 组装 IK 调用参数
            "link": link,  # 目标连杆
            "pos": self._to_entity_shape(p),  # 位置转实体期望形状
            "quat": self._to_entity_shape(q),  # 四元数转实体期望形状
            "init_qpos": self._to_entity_shape(full_init_qpos),  # 初始配置转实体期望形状
        }  # 结束 IK 参数字典构造
        if restrict_to_control_dofs:  # 若需限制为受控自由度
            ik_args["dofs_idx_local"] = self.dofs_idx  # 传入受控自由度索引
        if envs_idx is not None:  # 若提供了环境索引
            ik_args["envs_idx"] = envs_idx  # 传入环境索引

        out = self.entity.inverse_kinematics(**ik_args, **kw)  # 调用实体逆运动学
        return out if self._batched else out.unsqueeze(0)  # 非批量模式补回批次维后返回

    def solve_relative_delta(  # 求解末端执行器的相对增量
        self,  # 后端实例自身
        *,  # 其后的参数必须用关键字传入
        link_idx_local: int,  # 末端执行器连杆的本地索引
        dp: torch.Tensor,  # 线位移增量指令（米）
        dr: torch.Tensor,  # 角位移增量指令（弧度）
    ) -> torch.Tensor:  # 返回受控关节位置
        """Solve a relative end-effector delta using Genesis IK directly.

        Args:
            link_idx_local: Local link index for the end-effector link.
            dp: Linear delta command in meters.
            dr: Angular delta command in radians.
        """  # 中文释义：直接使用 Genesis IK 求解末端执行器的相对增量
        if self._link is None:  # 若后端尚未 build
            raise RuntimeError(  # 抛出运行时错误
                f"{self.controller_name}: backend must be build()'d before use.",  # 错误消息：使用前须先 build
            )  # 结束 RuntimeError 构造

        dp_2d = self._expect_2d(dp, 3).contiguous()  # 校验线位移为 (N, 3) 连续张量
        dr_2d = self._expect_2d(dr, 3).contiguous()  # 校验角位移为 (N, 3) 连续张量
        batch = dp_2d.shape[0]  # 取批次大小

        qpos = self.entity.get_dofs_position()  # 读取实体当前关节位置
        if qpos.ndim == 1:  # 若为一维
            qpos = qpos.unsqueeze(0)  # 增加批次维
        if qpos.shape[0] != batch:  # 若批次大小不匹配
            qpos = qpos.expand(batch, -1)  # 广播到目标批次
        qpos = qpos.to(self.device).contiguous()  # 移到设备并确保连续

        pos_cur, quat_cur = self.entity.forward_kinematics(  # 正运动学求当前末端位姿
            qpos=self._to_entity_shape(qpos),  # 关节位置转实体期望形状
            links_idx_local=[link_idx_local],  # 指定末端连杆索引
        )  # 结束正运动学调用
        pos_cur = pos_cur.reshape(-1, 3).to(self.device).contiguous()  # 位置展平为 (N, 3) 并移到设备
        quat_cur = quat_cur.reshape(-1, 4).to(self.device).contiguous()  # 四元数展平为 (N, 4) 并移到设备
        pos_tgt = (pos_cur + dp_2d).contiguous()  # 当前位置加线位移得到目标位置

        quat_delta = rpy_to_quat_wxyz_torch(dr_2d).contiguous()  # 将角位移 RPY 转为四元数增量
        quat_tgt = quat_mul_wxyz_torch(quat_delta, quat_cur).contiguous()  # 当前四元数左乘增量得到目标四元数
        quat_tgt = quat_normalize_torch(quat_tgt).contiguous()  # 归一化目标四元数

        q = self._ik(  # 调用 IK 求解
            link=self._link,  # 传入末端连杆
            pos=pos_tgt,  # 传入目标位置
            quat=quat_tgt,  # 传入目标四元数
            init_qpos=qpos,  # 传入初始配置
            restrict_to_control_dofs=True,  # 限制为受控自由度
            max_solver_iters=self.ik_max_iters or 80,  # 最大迭代次数（默认 80）
            damping=0.01 if self.ik_damping is None else self.ik_damping,  # 阻尼（默认 0.01）
        )  # 结束相对增量 IK 求解调用
        return self._q_to_ctrl(q).contiguous()  # 切片出受控自由度并返回

    def solve_targets(  # 将任务空间目标求解为受控关节位置
        self,  # 后端实例自身
        *,  # 其后的参数必须用关键字传入
        q_init: torch.Tensor | None,  # 初始全实体关节配置
        pos_tgt: torch.Tensor,  # 世界系目标位置（米）
        quat_tgt: torch.Tensor,  # 目标四元数（WXYZ 顺序）
        iterations: int | None = None,  # 最大求解器迭代次数
        integration_dt: float | None = None,  # 积分时间步长（秒）
        posture_targets: torch.Tensor | None = None,  # 后端使用的位形目标
        hold_mask: torch.Tensor | None = None,  # 需保持位置的环境布尔掩码
    ) -> torch.Tensor:  # 返回受控关节位置指令
        """Solve task-space targets into controlled joint positions.

        Args:
            q_init: Initial full-entity joint configuration.
            pos_tgt: Target positions in world-frame meters.
            quat_tgt: Target quaternions in WXYZ order.
            iterations: Maximum solver iterations. Defaults to None.
            integration_dt: Integration time step in seconds. Defaults to None.
            posture_targets: Posture targets used by the backend. Defaults to None.
            hold_mask: Boolean mask for environments that should hold position. Defaults to None.
        """  # 中文释义：将任务空间目标求解为受控关节位置
        del iterations, integration_dt, posture_targets  # 显式丢弃内部后端不使用的参数
        if self._link is None:  # 若后端尚未 build
            raise RuntimeError(  # 抛出运行时错误
                f"{self.controller_name}: backend must be build()'d before use.",  # 错误消息：使用前须先 build
            )  # 结束 RuntimeError 构造

        q = self._ik(  # 调用 IK 求解
            link=self._link,  # 传入末端连杆
            pos=pos_tgt,  # 传入目标位置
            quat=quat_tgt,  # 传入目标四元数
            init_qpos=q_init,  # 传入初始配置
            restrict_to_control_dofs=True,  # 限制为受控自由度
            **self._ik_kwargs(),  # 展开 IK 关键字参数
        )  # 结束任务空间 IK 求解调用
        q_cmd = self._q_to_ctrl(q).contiguous()  # 切片出受控自由度

        if hold_mask is not None:  # 若提供了保持掩码
            self._apply_hold_mask(q_cmd, hold_mask=hold_mask, q_init=q_init)  # 对保持环境应用初始位置

        return q_cmd  # 返回受控关节位置指令

    def _apply_hold_mask(  # 对需保持位置的环境套用初始关节位置
        self,  # 后端实例自身
        q_cmd: torch.Tensor,  # 待修改的关节位置指令
        *,  # 其后的参数必须用关键字传入
        hold_mask: torch.Tensor,  # 保持位置的环境掩码
        q_init: torch.Tensor | None,  # 初始关节配置
    ) -> None:  # 原地修改 q_cmd，无返回值
        hold = hold_mask.reshape(-1).to(device=q_cmd.device, dtype=torch.bool)  # 掩码展平并转到指令设备
        if hold.numel() != q_cmd.shape[0]:  # 若掩码长度与批次不符
            raise ValueError(f"{self.controller_name}: hold_mask batch mismatch.")  # 抛出批次不匹配错误
        if q_init is None:  # 若未提供初始配置
            seed = self._full_qpos_template(q_cmd.shape[0])  # 用当前关节位置作为种子
        else:  # 否则使用初始配置
            seed = q_init if q_init.ndim == 2 else q_init.view(1, -1)  # 规范化为 2D
        if seed.shape[0] == 1 and q_cmd.shape[0] > 1:  # 若种子批次为 1 而指令为批量
            seed = seed.expand(q_cmd.shape[0], -1)  # 广播到批量
        q_cmd[hold] = self._q_to_ctrl(seed.to(q_cmd.device))[hold]  # 将保持环境的指令替换为初始受控位置


__all__ = ["GenesisInternalPoseBackend", "make_pose_backend"]  # 声明本模块对外暴露的公共接口
