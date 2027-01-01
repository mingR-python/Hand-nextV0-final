# 模块说明：定义共享的刚体组件模型行为。
# 组件的数值参数以 float32 torch 张量形式存放在全局 DexSuite 设备上；
# 标量增益与限位会广播到模型自由度数量，向量输入则必须与自由度数量精确一致。
"""Define shared rigid-body component model behavior.

Component numeric parameters are stored as float32 torch tensors on the global
DexSuite device. Scalar gains and limits are broadcast to the model DoF count,
and vector inputs must match that count exactly.
"""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from abc import ABC  # 导入抽象基类，用于将 RigidBodyModel 声明为抽象类
from collections.abc import Sequence  # 导入序列抽象基类，用于参数类型注解
from pathlib import Path  # 导入路径类，用于检查模型文件是否存在

import torch  # 导入 PyTorch 张量库

from dexsuite.utils import get_device  # 导入获取全局设备的工具函数


class RigidBodyModel(ABC):  # 刚体组件模型抽象基类：由模型资产描述的刚体机器人组件
    # 说明：属性 model_path 为组件模型文件路径；dof 为受控自由度数量；
    # device 为组件张量所在设备；kp/kv 为比例/微分增益；force_range 为力矩限位；q_lo/q_hi 为关节上下限。
    """Represent a rigid robot component described by a model asset.

    Attributes:
        model_path: Path to the component model file.
        dof: Number of controlled degrees of freedom.
        device: Torch device used for component tensors.
        kp: Proportional gains as a `(dof,)` float32 tensor, or `None`.
        kv: Derivative gains as a `(dof,)` float32 tensor, or `None`.
        force_range: Effort limits as a `(dof,)` float32 tensor, or `None`.
        q_lo: Lower joint limits as a `(dof,)` float32 tensor, or `None`.
        q_hi: Upper joint limits as a `(dof,)` float32 tensor, or `None`.
    """

    model_path: str  # 模型文件路径（类属性，子类必须定义）
    dof: int  # 受控自由度数量（类属性，子类必须定义）
    control_dofs_index: list[int] | None = None  # 受控自由度在实体自由度向量中的下标（可选）
    kp: float | Sequence[float] | torch.Tensor | None = None  # 比例增益（标量/序列/张量/空）
    kv: float | Sequence[float] | torch.Tensor | None = None  # 微分增益（标量/序列/张量/空）
    force_range: float | Sequence[float] | torch.Tensor | None = None  # 力矩限位（标量/序列/张量/空）
    q_lo: float | Sequence[float] | torch.Tensor | None = None  # 关节下限（标量/序列/张量/空）
    q_hi: float | Sequence[float] | torch.Tensor | None = None  # 关节上限（标量/序列/张量/空）
    fixed_base: bool = True  # 是否固定基座（默认固定）

    def __init__(self) -> None:  # 构造方法：初始化并校验必需的类字段
        """Initialize the rigid-body model and validate required class fields."""  # 说明：初始化并校验必需字段
        if self.model_path is None or self.dof is None:  # 若模型路径或自由度未定义
            raise NotImplementedError("model_path and dof must be defined")  # 报未实现错误
        if not Path(self.model_path).exists():  # 若模型文件不存在
            from dexsuite.utils.models_utils import MISSING_ASSET_HINT  # 延迟导入缺失资产提示信息

            raise FileNotFoundError(f"{type(self).__name__}: {self.model_path} is missing. {MISSING_ASSET_HINT}")  # 报文件不存在错误

        self.device = get_device()  # 获取全局设备并保存

        self.kp = self._process_param(self.kp, self.dof, self.device, "kp")  # 处理比例增益为设备张量
        self.kv = self._process_param(self.kv, self.dof, self.device, "kv")  # 处理微分增益为设备张量
        self.force_range = self._process_param(  # 处理力矩限位为设备张量
            self.force_range,  # 原始力矩限位值
            self.dof,  # 目标自由度数量
            self.device,  # 目标设备
            "force_range",  # 参数名
        )
        self.q_lo = self._process_param(self.q_lo, self.dof, self.device, "q_lo")  # 处理关节下限为设备张量
        self.q_hi = self._process_param(self.q_hi, self.dof, self.device, "q_hi")  # 处理关节上限为设备张量

    def _process_param(  # 将组件参数转换或广播为设备张量
        self,  # 实例自身
        value: float | Sequence[float] | torch.Tensor | None,  # 标量、序列、张量或空参数值
        size: int,  # 所需的一维张量长度
        device: torch.device,  # 目标 torch 设备
        name: str,  # 参数名（用于校验报错）
    ) -> torch.Tensor | None:  # 返回 (size,) float32 张量或 None
        # 说明：参数 value 为标量、序列、张量或 None；size 为所需一维长度；device 为目标设备；name 为参数名。
        # 返回位于 device 上的 (size,) float32 张量，未提供值时返回 None。
        # 抛出：TypeError 当 value 类型不支持；ValueError 当 value 无法广播到 (size,)。
        """Convert or broadcast a component parameter to a device tensor.

        Args:
            value: Scalar, sequence, tensor, or `None` parameter value.
            size: Required one-dimensional tensor length.
            device: Destination torch device.
            name: Parameter name used in validation errors.

        Returns:
            `(size,)` float32 tensor on `device`, or `None` when no value was supplied.

        Raises:
            TypeError: When `value` has an unsupported type.
            ValueError: When `value` cannot be broadcast to `(size,)`.
        """
        if value is None:  # 若未提供值
            return None  # 返回 None

        if isinstance(value, torch.Tensor):  # 若为张量
            t = value.to(device)  # 直接迁移到目标设备
        elif isinstance(value, (float, int)):  # 若为标量
            t = torch.full((size,), float(value), device=device, dtype=torch.float32)  # 用标量填充生成 (size,) 张量
        elif isinstance(value, Sequence):  # 若为序列
            t = torch.tensor(value, device=device, dtype=torch.float32)  # 由序列构造 float32 张量
        else:  # 其他类型
            raise TypeError(f"Unsupported type for {name}: {type(value)}")  # 报不支持的类型错误

        if t.numel() == 1 and size > 1:  # 若为单元素且需要广播
            return t.expand(size)  # 广播到指定长度
        if t.shape != (size,):  # 若形状不匹配
            raise ValueError(  # 报形状错误
                f"{name} has wrong shape. Expected ({size},) or scalar, "  # 期望形状说明
                f"but got {t.shape}",  # 实际形状
            )
        return t  # 返回处理后的张量

    def default_qpos(self) -> torch.Tensor:  # 返回组件的默认关节位形
        # 说明：子类可在硬件模型有意义的标称初始位姿时覆盖此方法；基类实现返回全零。
        # 返回：包含关节位置的 (dof,) float32 张量。
        """Return the default joint configuration for the component.

        Subclasses may override this when a hardware model has a meaningful
        nominal home pose. The base implementation returns zeros on the
        component device.

        Returns:
            `(dof,)` float32 tensor containing joint positions.
        """
        return torch.zeros(self.dof, device=self.device, dtype=torch.float32)  # 返回全零的默认关节位置张量
