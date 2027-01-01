# 模块说明：定义机械臂模型基类。
# 机械臂位姿使用米与弧度，四元数采用 WXYZ 顺序；模块化机械臂延迟加载适配器目录，
# 一体化机械臂则在同一实体的自由度向量中描述其内置夹爪关节。
"""Define manipulator model base classes.

Manipulator poses use meters and radians, with quaternions stored in WXYZ order
where present. Modular arms load adapter catalogs lazily, while integrated arms
describe their built-in gripper joints in the same entity DoF vector.
"""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import inspect  # 导入内省模块，用于定位类定义所在文件
from collections.abc import Sequence  # 导入序列抽象基类，用于自由度下标注解
from pathlib import Path  # 导入路径类，用于查找适配器 YAML 文件

import torch  # 导入 PyTorch 张量库

from dexsuite.core.components.base import RigidBodyModel  # 导入刚体组件模型基类
from dexsuite.utils import load_component_yaml  # 导入加载组件 YAML 文件的工具函数


class ArmModel(RigidBodyModel):  # 机械臂模型基类：表示机器人机械臂的共享元数据
    # 说明：子类定义模型资产、自由度数量、末端执行器连杆与控制器/机器人工厂使用的根连杆；
    # 模块化机械臂还可在模型类旁提供安装适配器 YAML 文件。
    # 属性 end_link 为 IK/OSC 使用的末端连杆名；root_link 为建议用于锚定或摆放的连杆名；
    # home_q 为标称臂关节位形 (dof,) float32 张量；kp/kv 为各关节比例/微分增益；force_range 为力矩限位；q_lo/q_hi 为关节上下限。
    """Represent shared metadata for robotic manipulator models.

    Subclasses define the model asset, DoF count, end-effector link, and root
    link used by controllers and robot factories. Modular arms may also provide
    a mount adapter YAML file next to the model class.

    Attributes:
        end_link: End-effector link name used for IK and OSC.
        root_link: Link name recommended for anchoring or placement.
        home_q: Nominal arm joint configuration as a `(dof,)` float32 tensor.
        kp: Per-joint proportional gains as a `(dof,)` float32 tensor, or `None`.
        kv: Per-joint derivative gains as a `(dof,)` float32 tensor, or `None`.
        force_range: Per-joint effort limits as a `(dof,)` float32 tensor, or `None`.
        q_lo: Lower joint limits as a `(dof,)` float32 tensor, or `None`.
        q_hi: Upper joint limits as a `(dof,)` float32 tensor, or `None`.
    """

    end_link: str  # 末端执行器连杆名（类属性，子类必须定义）
    root_link: str  # 建议用于锚定的根连杆名（类属性，子类必须定义）
    home_q: torch.Tensor  # 标称臂关节位形（类属性，子类必须定义）

    kp: torch.Tensor | None = None  # 各关节比例增益（可选）
    kv: torch.Tensor | None = None  # 各关节微分增益（可选）
    force_range: torch.Tensor | None = None  # 各关节力矩限位（可选）
    q_lo: torch.Tensor | None = None  # 各关节下限（可选）
    q_hi: torch.Tensor | None = None  # 各关节上限（可选）

    _adapter_yaml: str | None = None  # 显式指定的适配器 YAML 文件名（可选）

    @classmethod  # 类方法装饰器
    def _load_adapter_yaml(cls) -> dict:  # 定位并加载安装适配器 YAML 文件
        # 说明：按以下顺序查找 YAML 文件：1. _adapter_yaml 中显式定义的路径；
        # 2. 若设置了 _registry_name 则为 <registry>_adapters.yaml；3. 类定义旁的 <module>_adapters.yaml。
        # 返回：解析后的适配器规格，未找到文件时返回空字典。
        """Locate and load the mount-adapter YAML file.

        The method searches for the YAML file in the following order:
            1. The explicit path defined in _adapter_yaml.
            2. A file named <registry>_adapters.yaml if _registry_name is set.
            3. A file named <module>_adapters.yaml next to the class definition.

        Returns:
            Parsed adapter specification, or an empty dictionary when no file is found.
        """
        model_file = Path(inspect.getfile(cls))  # 取得类定义所在文件的路径

        if cls._adapter_yaml:  # 若显式指定了适配器 YAML
            adapter_path = Path(cls._adapter_yaml)  # 构造其路径
            if not adapter_path.is_absolute():  # 若为相对路径
                adapter_path = model_file.with_name(cls._adapter_yaml)  # 相对类定义文件所在目录解析
            if adapter_path.exists():  # 若该文件存在
                return load_component_yaml(adapter_path)  # 加载并返回该 YAML

        registry_name = getattr(cls, "_registry_name", None)  # 取类的注册名（可能不存在）
        if registry_name:  # 若存在注册名
            adapter_path = model_file.with_name(  # 构造 <registry>_adapters.yaml 路径
                f"{registry_name.lower()}_adapters.yaml",  # 注册名小写拼文件名
            )
            if adapter_path.exists():  # 若该文件存在
                return load_component_yaml(adapter_path)  # 加载并返回该 YAML

        adapter_path = model_file.with_name(f"{model_file.stem}_adapters.yaml")  # 构造 <module>_adapters.yaml 路径
        if adapter_path.exists():  # 若该文件存在
            return load_component_yaml(adapter_path)  # 加载并返回该 YAML

        return {}  # 均未找到则返回空字典


class ModularManipulatorModel(ArmModel):  # 模块化机械臂模型：接受独立夹爪附件的机械臂
    # 说明：适配器元数据将夹爪注册键映射到安装位姿与可选安装几何；
    # 适配器目录从 YAML 延迟读取，使导入模型类时不产生文件 I/O。
    # 属性 has_builtin_gripper 表示机械臂资产是否包含内置夹爪。
    """Represent an arm that accepts separate gripper attachments.

    Adapter metadata maps gripper registry keys to mount poses and optional
    mount geometry. The adapter catalog is read lazily from YAML so importing
    model classes does not perform file I/O.

    Attributes:
        has_builtin_gripper: Whether the manipulator asset includes a built-in gripper.
    """

    has_builtin_gripper = False  # 模块化机械臂无内置夹爪

    @property  # 属性装饰器
    def adapters(self) -> dict[str, dict]:  # 返回夹爪安装适配器目录
        # 说明：目录将夹爪注册键映射到对应适配器规格；关联的 YAML 文件首次访问时延迟加载并缓存到实例，避免导入时 I/O。
        # 返回：夹爪注册键到适配器规格的映射。
        """Return the adapter catalog for attaching grippers.

        The catalog maps gripper registry keys to their corresponding adapter
        specifications. The associated YAML file is loaded lazily on first
        access and cached on the instance to avoid I/O at import time.

        Returns:
            Mapping from gripper registry key to adapter specification.
        """
        cache_attr = "_adapters_cache"  # 缓存属性名
        if not hasattr(self, cache_attr):  # 若尚未缓存
            setattr(self, cache_attr, self._load_adapter_yaml())  # 加载 YAML 并缓存到实例属性
        return getattr(self, cache_attr)  # 返回缓存（或刚加载）的适配器目录


class IntegratedManipulatorModel(ArmModel):  # 一体化机械臂模型：夹爪属于同一模型资产
    # 说明：内置夹爪自由度以全实体自由度下标表示；若未显式给出下标，则假设夹爪占据模型末尾连续自由度。
    # 属性 has_builtin_gripper 表示是否含内置夹爪；builtin_gripper_dof 为内置夹爪自由度数量；
    # builtin_gripper_root_link 为表达内置夹爪根坐标系的连杆；builtin_gripper_control_dofs_index 为夹爪关节的全实体自由度下标；
    # builtin_gripper_q_lo/q_hi 为夹爪关节上下限；builtin_gripper_home_q 为夹爪标称位形；
    # builtin_gripper_tcp_pose 为夹爪根坐标系下的 TCP 位姿 [x,y,z,roll,pitch,yaw]；
    # tactile 表示是否暴露触觉垫；builtin_tactile_links 为触觉垫连杆名；builtin_tactile_grid_size 为触觉网格分辨率；builtin_tactile_point_distance 为采样间距（米）。
    """Represent an arm whose gripper is part of the same model asset.

    Built-in gripper DoFs are expressed in full-entity DoF indices. If explicit
    indices are omitted, the gripper is assumed to occupy the final contiguous
    DoFs in the model.

    Attributes:
        has_builtin_gripper: Whether the manipulator asset includes a built-in gripper.
        builtin_gripper_dof: Number of DoFs in the built-in gripper.
        builtin_gripper_root_link: Link whose frame expresses the built-in gripper root.
        builtin_gripper_control_dofs_index: Full-entity DoF indices for gripper joints, or `None` to use trailing DoFs.
        builtin_gripper_q_lo: Lower gripper joint limits as a `(builtin_gripper_dof,)` float32 tensor, or `None`.
        builtin_gripper_q_hi: Upper gripper joint limits as a `(builtin_gripper_dof,)` float32 tensor, or `None`.
        builtin_gripper_home_q: Nominal gripper configuration as a `(builtin_gripper_dof,)` float32 tensor, or `None`.
        builtin_gripper_tcp_pose: TCP pose `[x, y, z, roll, pitch, yaw]` in the gripper root frame, or `None`.
        tactile: Whether this integrated manipulator exposes tactile pads.
        builtin_tactile_links: Link names to expose as tactile pads, or `None`.
        builtin_tactile_grid_size: Genesis force-grid resolution for each tactile pad, or `None`.
        builtin_tactile_point_distance: Spacing in meters between tactile sample points, or `None`.
    """

    has_builtin_gripper = True  # 一体化机械臂含内置夹爪

    builtin_gripper_dof: int  # 内置夹爪自由度数量（类属性，子类必须定义）
    builtin_gripper_root_link: str  # 内置夹爪根连杆名（类属性，子类必须定义）
    builtin_gripper_control_dofs_index: Sequence[int] | None = None  # 夹爪关节全实体自由度下标（可选）

    builtin_gripper_q_lo: torch.Tensor | None = None  # 夹爪关节下限（可选）
    builtin_gripper_q_hi: torch.Tensor | None = None  # 夹爪关节上限（可选）
    builtin_gripper_home_q: torch.Tensor | None = None  # 夹爪标称位形（可选）

    builtin_gripper_tcp_pose: torch.Tensor | None = None  # 夹爪根坐标系下的 TCP 位姿（可选）

    tactile: bool = False  # 是否暴露触觉垫（默认否）
    builtin_tactile_links: Sequence[str] | None = None  # 触觉垫连杆名（可选）
    builtin_tactile_grid_size: tuple[int, int, int] | None = None  # 触觉力网格分辨率（可选）
    builtin_tactile_point_distance: float | None = None  # 触觉采样点间距（米，可选）

    @property  # 属性装饰器
    def gripper_dofs_index(self) -> tuple[int, ...]:  # 返回内置夹爪在实体自由度向量中的下标
        # 说明：当夹爪关节不是末尾连续自由度时，一体化模型应定义 builtin_gripper_control_dofs_index。
        # 返回：内置夹爪的全实体自由度下标元组。
        # 抛出：AttributeError 当未定义 builtin_gripper_dof；ValueError 当配置下标数量与夹爪自由度不符。
        """Return built-in gripper DoF indices in the full entity DoF vector.

        Integrated models should define builtin_gripper_control_dofs_index when
        the gripper joints are not the final contiguous DoFs.

        Returns:
            A tuple of full-entity DoF indices for the built-in gripper.

        Raises:
            AttributeError: If builtin_gripper_dof is not defined.
            ValueError: If configured indices do not match the gripper DoF count.
        """
        dof = getattr(self, "builtin_gripper_dof", None)  # 读取内置夹爪自由度数量
        if dof is None:  # 若未定义
            raise AttributeError(  # 报属性错误
                "integrated manipulator must define builtin_gripper_dof",  # 错误信息
            )
        dof = int(dof)  # 转为整数
        explicit = getattr(self, "builtin_gripper_control_dofs_index", None)  # 读取显式下标（可选）
        if explicit is None:  # 若未显式给出
            return tuple(range(int(self.dof) - dof, int(self.dof)))  # 使用末尾连续自由度下标

        indices = tuple(int(i) for i in explicit)  # 将显式下标逐项转为整数元组
        if len(indices) != dof:  # 若下标数量与夹爪自由度不符
            raise ValueError(  # 报数值错误
                "builtin_gripper_control_dofs_index length "  # 错误信息前半
                f"{len(indices)} does not match builtin_gripper_dof {dof}.",  # 错误信息后半
            )
        return indices  # 返回显式下标元组
