# 模块说明：定义机械臂到夹爪的安装座变换。
# 安装座与夹爪偏移以 float32 torch 张量存放在全局 DexSuite 设备上；位置单位米，四元数采用 WXYZ 顺序。
"""Define arm-to-gripper mount transforms.

Mount and gripper offsets are stored as float32 torch tensors on the global
DexSuite device. Positions use meters, and quaternions use WXYZ order.
"""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from collections.abc import Sequence  # 导入序列抽象基类，用于位姿参数注解

import torch  # 导入 PyTorch 张量库

from dexsuite.utils import get_device  # 导入获取全局设备的工具函数


class GripperMount:  # 安装座类：表示机械臂到夹爪适配器的位姿与几何
    # 说明：属性 mount_type 为安装座类型标识；mount_pos 为相对机械臂法兰的安装座位置 (3,) 张量；
    # mount_quat 为相对机械臂法兰的安装座姿态 (4,) WXYZ 四元数张量；
    # geometry 为视觉或碰撞构建的几何元数据；gripper_pos/gripper_quat 为相对安装座的夹爪根位姿；device 为张量设备。
    """Represent the pose and geometry of an arm-to-gripper adapter.

    Attributes:
        mount_type: Mount type identifier.
        mount_pos: `(3,)` float32 tensor for mount position relative to the arm flange.
        mount_quat: `(4,)` float32 tensor for mount orientation relative to the arm flange in WXYZ order.
        geometry: Geometry metadata for visual or collision construction.
        gripper_pos: `(3,)` float32 tensor for gripper-root position relative to the mount.
        gripper_quat: `(4,)` float32 tensor for gripper-root orientation relative to the mount in WXYZ order.
        device: Torch device used for mount tensors.
    """

    def __init__(  # 构造方法
        self,  # 实例自身
        mount_type: str = "invisible",  # 安装座类型标识（默认不可见）
        mount_pos: Sequence[float] | torch.Tensor = (0.0, 0.0, 0.0),  # 安装座相对法兰的位置（默认原点）
        mount_quat: Sequence[float] | torch.Tensor = (1.0, 0.0, 0.0, 0.0),  # 安装座相对法兰的姿态（默认单位四元数）
        geometry: dict | None = None,  # 安装座几何元数据（默认 None）
        gripper_pos: Sequence[float] | torch.Tensor = (0.0, 0.0, 0.0),  # 夹爪根相对安装座的位置（默认原点）
        gripper_quat: Sequence[float] | torch.Tensor = (1.0, 0.0, 0.0, 0.0),  # 夹爪根相对安装座的姿态（默认单位四元数）
    ):
        # 说明：初始化安装座对象。
        """Initialize the object.

        Args:
        mount_type: Mount type identifier. Defaults to "invisible".
        mount_pos: Mount position `[x, y, z]` relative to the arm flange. Defaults to (0.0, 0.0, 0.0).
        mount_quat: Mount orientation `[w, x, y, z]` relative to the arm flange. Defaults to (1.0, 0.0, 0.0, 0.0).
        geometry: Mount geometry metadata. Defaults to None.
        gripper_pos: Gripper-root position `[x, y, z]` relative to the mount. Defaults to (0.0, 0.0, 0.0).
        gripper_quat: Gripper-root orientation `[w, x, y, z]` relative to the mount. Defaults to (1.0, 0.0, 0.0, 0.0).
        """
        self.device = get_device()  # 获取全局设备并保存
        self.mount_type = mount_type  # 保存安装座类型标识
        self.mount_pos = torch.tensor(  # 将安装座位置转为设备上的 float32 张量
            mount_pos,  # 原始位置序列或张量
            device=self.device,  # 目标设备
            dtype=torch.float32,  # 数据类型 float32
        )
        self.mount_quat = torch.tensor(  # 将安装座姿态转为设备上的 float32 张量
            mount_quat,  # 原始姿态四元数
            device=self.device,  # 目标设备
            dtype=torch.float32,  # 数据类型 float32
        )
        self.geometry = geometry or {}  # 保存几何元数据（缺省为空字典）

        self.gripper_pos = torch.tensor(  # 将夹爪根位置转为设备上的 float32 张量
            gripper_pos,  # 原始夹爪位置序列或张量
            device=self.device,  # 目标设备
            dtype=torch.float32,  # 数据类型 float32
        )
        self.gripper_quat = torch.tensor(  # 将夹爪根姿态转为设备上的 float32 张量
            gripper_quat,  # 原始夹爪姿态四元数
            device=self.device,  # 目标设备
            dtype=torch.float32,  # 数据类型 float32
        )
