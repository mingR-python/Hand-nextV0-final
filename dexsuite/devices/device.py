"""Base interface for teleoperation devices."""
# 中文释义：遥操作设备的基类接口。

from __future__ import annotations  # 启用延迟注解求值

from abc import ABC  # 导入抽象基类，用于定义不可直接实例化的设备基类
from typing import Any  # 引入 Any 类型标注

import numpy as np  # 数值计算库，用于对 pose 数组做裁剪


class Device(ABC):
    """Base class for devices that generate robot actions.

    The common action format used across DexSuite device backends is a
    dictionary with a few conventional keys:

    - pose: A 6D or 7D pose action (list/array of floats).
    - gripper: Optional gripper action (usually a 1-element list).
    - reset: Optional reset trigger (usually a 1-element list).
    - event: Optional raw event payload.
    - meta: Optional metadata about the device and connection.

    Device implementations may update their action in a background thread
    (keyboard, SpaceMouse) or compute the action on demand (Vive).
    """
    # 中文释义：生成机器人动作的通用设备基类。DexSuite 各设备后端统一使用字典表示动作，
    # 约定键包括 pose（6 或 7 维位姿）、gripper（夹爪动作）、reset（复位触发）、event（原始事件）
    # 和 meta（设备与连接元信息）；实现可在后台线程更新动作（键盘、SpaceMouse）或按需计算（Vive）。

    def __init__(self, controller: str, normalized: bool, gripper: bool) -> None:
        # 初始化设备基类，记录控制器名称、是否归一化、是否启用夹爪
        self.controller = str(controller)  # 控制器名称转为字符串保存
        self.normalized = bool(normalized)  # 是否对动作做归一化裁剪（转 bool）
        self.gripper = bool(gripper)  # 是否启用夹爪动作（转 bool）
        self.action: dict[str, Any] = {}  # 初始化动作字典，供子类填充

    def get_action(self) -> dict[str, Any]:
        """Return the latest action dictionary.

        If normalized is True and the action contains a pose entry, pose values
        are clipped to the [-1, 1] range.

        Returns:
            The latest action dictionary.
        """
        # 中文释义：返回最新动作字典；若 normalized 为真且动作含 pose，则把 pose 各分量裁剪到 [-1, 1]。
        if self.normalized and self.action.get("pose") is not None:  # 需要归一化且存在 pose 时
            pose = np.asarray(self.action["pose"], dtype=float).reshape(-1)  # 把 pose 转成浮点一维数组
            self.action["pose"] = np.clip(pose, -1.0, 1.0).tolist()  # 裁剪到 [-1,1] 并转回列表写回
        return self.action  # 返回动作字典
