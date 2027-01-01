# 模块说明：机器人摆放与工作区布局的配置选项。
"""Configuration options for robot placement and workspace layout."""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import math  # 导入数学库（用于角度换算）
from dataclasses import dataclass, field  # 导入数据类装饰器与字段工厂

from dexsuite.utils.options_utils import load_layout_preset  # 导入加载布局预设的工具函数

from .options import Quat, Vec3  # 导入四元数与三维向量类型别名


def _norm_pose_block(block: dict) -> dict:  # 归一化 YAML 中的位姿字典
    # 说明：将多种姿态格式（角度制、弧度制、四元数）转换为含 pos、yaw_rad、quat 的统一格式；
    # 四元数优先于偏航角。block 须含 'pos' 键，可含 'quat'、'yaw_rad' 或 'yaw_deg'。
    # 返回：含 'pos'、'yaw_rad'、'quat' 的字典。抛出：TypeError 当 block 不是字典。
    """Normalize a pose dictionary from a YAML configuration.

    This function converts various orientation formats (degrees, radians,
    quaternion) into a consistent format with pos, yaw_rad, and quat.
    Quaternion takes precedence over yaw.

    Args:
        block: A dictionary containing pose information, typically from YAML.
            It must contain a 'pos' key. It may contain 'quat', 'yaw_rad', or
            'yaw_deg'.

    Returns:
        A dictionary with keys 'pos', 'yaw_rad', and 'quat'.

    Raises:
        TypeError: If the input block is not a dictionary.
    """
    if not isinstance(block, dict):  # 若 block 不是字典
        raise TypeError("Pose block must be a mapping.")  # 报类型错误
    pos = tuple(block["pos"])  # 读取位置并转为元组
    q = block.get("quat")  # 读取四元数（可能不存在）
    if q is not None:  # 若提供了四元数
        return {"pos": pos, "quat": tuple(q), "yaw_rad": 0.0}  # 返回四元数优先的统一字典（yaw 置 0）
    yaw_rad = block.get("yaw_rad")  # 读取弧度偏航角
    yaw_deg = block.get("yaw_deg")  # 读取角度偏航角
    if yaw_rad is None and yaw_deg is not None:  # 若只有角度制
        yaw_rad = float(yaw_deg) * math.pi / 180.0  # 将角度转为弧度
    if yaw_rad is None:  # 若仍无偏航角
        yaw_rad = 0.0  # 默认置 0
    return {"pos": pos, "yaw_rad": float(yaw_rad), "quat": None}  # 返回统一字典（无四元数）


@dataclass(slots=True)  # 使用 slots 的数据类
class PoseOptions:  # 位姿选项类：表示世界系中的六自由度位姿
    # 说明：姿态可用偏航角或四元数指定；若给出四元数则优先，且 yaw_rad 须为 0。
    # 属性 pos 为位置；yaw_rad 为绕 z 轴旋转（弧度）；quat 为四元数姿态。
    """Represent a 6-DoF pose in the world frame.

    Orientation can be specified using either a yaw angle or a quaternion.
    If a quaternion is provided, it takes precedence and yaw_rad must be zero.

    Attributes:
        pos: The (x, y, z) position.
        yaw_rad: The rotation around the z-axis in radians.
        quat: The (w, x, y, z) orientation as a quaternion.
    """

    pos: Vec3 = (0.0, 0.0, 0.0)  # 位置（默认原点）
    yaw_rad: float = 0.0  # 绕 z 轴偏航角（弧度，默认 0）
    quat: Quat | None = None  # 四元数姿态（默认 None）

    def __post_init__(self) -> None:  # 构造后校验姿态未被重复指定
        """Validate that orientation is not over-specified."""  # 说明：校验姿态未被过度指定
        if self.quat is not None and abs(float(self.yaw_rad)) > 1e-12:  # 若同时给出四元数与非零偏航角
            raise ValueError(  # 报数值错误
                "PoseOptions: provide either quat or yaw_rad (quat takes precedence, yaw_rad must be 0 when quat is set).",  # 错误信息
            )


@dataclass(slots=True)  # 使用 slots 的数据类
class LayoutOptions:  # 布局选项类：定义机器人在环境中的摆放
    # 说明：双臂配置须使用配置文件中命名的预设来定义左右臂位姿；单臂配置可直接显式设定位姿。
    # 属性 preset 为双臂布局预设名；params 为布局附加参数字典；single 为单臂显式位姿；left/right 为双臂左右位姿（由预设解析）。
    """Define the placement of robots in the environment.

    For bimanual setups, a named preset from a configuration file must be
    used to define the poses of the left and right arms. For single-arm
    setups, the pose can be set explicitly.

    Attributes:
        preset: The name of a layout preset for bimanual setups, found in
            the configuration files.
        params: A dictionary of additional parameters for the layout.
        single: The explicit pose for a single-arm setup.
        left: The pose for the left arm in a bimanual setup (resolved from
            preset).
        right: The pose for the right arm in a bimanual setup (resolved from
            preset).
    """

    preset: str | None = None  # 双臂布局预设名（默认 None）
    params: dict[str, object] = field(default_factory=dict)  # 布局附加参数（默认空字典）

    single: PoseOptions | None = None  # 单臂显式位姿（默认 None）
    left: PoseOptions | None = None  # 左臂位姿（默认 None）
    right: PoseOptions | None = None  # 右臂位姿（默认 None）

    def resolve_bimanual(  # 从配置文件加载并解析双臂布局预设
        self,  # 实例自身
        left_model: str,  # 左机械臂型号名
        right_model: str,  # 右机械臂型号名
    ) -> tuple[PoseOptions, PoseOptions]:  # 返回左右臂位姿选项对
        # 说明：参数 left_model/right_model 为左右机械臂型号名。
        # 返回：解析后的左右臂 PoseOptions 元组。
        # 抛出：ValueError 当需要预设但未提供，或预设在该型号配置中找不到。
        """Load and resolve bimanual layout presets from configuration files.

        Args:
            left_model: The model name of the left manipulator.
            right_model: The model name of the right manipulator.

        Returns:
            A tuple containing the resolved PoseOptions for the left and
            right arms.

        Raises:
            ValueError: If a preset is required but not provided, or if the
                preset is not found in the configuration files for the given
                models.
        """
        if not self.preset:  # 若未提供预设名
            raise ValueError("Bimanual layout requires a preset name (string).")  # 报缺少预设错误
        L = load_layout_preset(left_model)  # noqa: N806  # 加载左臂型号的布局预设（变量名沿用大写，忽略命名规范检查）
        R = load_layout_preset(right_model)  # noqa: N806  # 加载右臂型号的布局预设
        if self.preset not in L or "left" not in L[self.preset]:  # 若左臂型号中找不到该预设或缺少 left 块
            raise ValueError(  # 报预设缺失错误
                f"Preset '{self.preset}' not found for '{left_model}' or missing 'left' block.",  # 错误信息
            )
        if self.preset not in R or "right" not in R[self.preset]:  # 若右臂型号中找不到该预设或缺少 right 块
            raise ValueError(  # 报预设缺失错误
                f"Preset '{self.preset}' not found for '{right_model}' or missing 'right' block.",  # 错误信息
            )
        left_kwargs = _norm_pose_block(L[self.preset]["left"])  # 归一化左臂位姿块
        right_kwargs = _norm_pose_block(R[self.preset]["right"])  # 归一化右臂位姿块
        return PoseOptions(**left_kwargs), PoseOptions(**right_kwargs)  # 构造并返回左右位姿选项

    def describe(self) -> str:  # 返回布局配置的字符串描述
        # 说明：返回当前布局选项的描述性字符串。
        """Return a string description of the layout configuration.

        Returns:
            A descriptive string of the current layout options.
        """
        mode = "bimanual" if (self.left or self.right) else "single"  # 依据是否设左右臂判断模式
        return f"LayoutOptions(mode={mode}, preset={self.preset}, params={self.params})"  # 返回格式化描述字符串
