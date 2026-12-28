"""Normalize camera presets, target names, and transforms."""
# 中文释义：规范化相机预设、目标名称与变换。

from __future__ import annotations  # 启用延迟注解求值

from typing import Any  # 任意类型占位

import torch  # PyTorch 张量计算库


def normalize_camera_target_id(obj: object, fallback: str) -> str:  # 规范化相机目标 id
    """Return a normalized identifier for matching camera presets.

    Args:
        obj: Object or class to identify.
        fallback: Fallback string when no name is available.

    Returns:
        Lowercase identifier with surrounding whitespace removed.
    """
    # 中文释义：返回用于匹配相机预设的规范化标识符。
    registry_name = getattr(obj, "_registry_name", None)  # 优先取注册名
    name = registry_name or getattr(obj, "__name__", None)  # 否则取类名
    if name is None:  # 仍无名字
        name = obj.__class__.__name__ or fallback  # 用实例类名或回退值
    return str(name).strip().lower()  # 去除空白并转小写


def parse_bimanual_camera_side(cam_name: str) -> str | None:  # 从相机名解析左右侧
    """Infer a bimanual side marker from a camera name.

    Args:
        cam_name: Camera name requested by the user.

    Returns:
        `left` or `right` when present, otherwise `None`.
    """
    # 中文释义：从相机名称推断双手左右侧标记。
    normalized_name = str(cam_name).strip().lower()  # 规范化名称
    if normalized_name.startswith("left_") or normalized_name.endswith("_left"):  # 名称含 left 前缀或后缀
        return "left"  # 返回 left
    if normalized_name.startswith("right_") or normalized_name.endswith("_right"):  # 名称含 right 前缀或后缀
        return "right"  # 返回 right
    return None  # 无侧标记返回 None


def dynamic_camera_targets(  # 生成动态相机名与夹爪标签对
    requested_name: str,  # 请求的相机名
    *,  # 之后为仅关键字参数
    is_bimanual: bool,  # 是否为双臂机器人
    single_label: str,  # 单臂时的夹爪标签
) -> list[tuple[str, str]]:  # 返回 (相机名, 标签) 列表
    """Return concrete camera names and gripper labels for a dynamic request.

    Args:
        requested_name: Public camera name from the camera options.
        is_bimanual: Whether both left and right gripper labels are present.
        single_label: Gripper label used for single-arm robots.

    Returns:
        Pairs of concrete camera name and target gripper label.
    """
    # 中文释义：为动态相机请求返回具体相机名与夹爪标签对。
    if not is_bimanual:  # 单臂机器人
        return [(requested_name, single_label)]  # 直接返回单个配对
    side = parse_bimanual_camera_side(requested_name)  # 解析侧标记
    if side in ("left", "right"):  # 名称已带侧标记
        return [(requested_name, side)]  # 返回单个配对
    return [(f"left_{requested_name}", "left"), (f"right_{requested_name}", "right")]  # 生成左右两个配对


def dynamic_camera_overrides(preset: dict[str, Any], entry: str) -> dict[str, object]:  # 提取规范化覆盖块
    """Return normalized dynamic-camera override blocks from a preset.

    Args:
        preset: Raw dynamic camera preset mapping.
        entry: Preset name used in validation errors.

    Returns:
        Override mapping keyed by normalized manipulator or gripper id.

    Raises:
        TypeError: When the override block is not a mapping.
    """
    # 中文释义：从预设返回规范化后的动态相机覆盖块。
    raw_overrides = preset.get("overrides")  # 先取 overrides 键
    if raw_overrides is None:  # 无 overrides 键
        raw_overrides = preset.get("by")  # 尝试取 by 键
    if raw_overrides is None:  # 仍无
        raw_overrides = {}  # 用空字典
    if not isinstance(raw_overrides, dict):  # 覆盖块非映射
        raise TypeError(  # 抛类型错误
            f"Dynamic preset '{entry}' overrides must be a mapping.",  # 报错信息
        )  # 结束类型错误构造
    return {str(key).strip().lower(): value for key, value in raw_overrides.items()}  # 键规范化后返回


def select_dynamic_camera_override(  # 选择匹配的相机覆盖块
    *,  # 之后为仅关键字参数
    entry: str,  # 预设名（用于报错）
    default: dict[str, Any],  # 默认预设块
    overrides: dict[str, object],  # 规范化覆盖块
    manip_obj: object,  # 机械臂对象
    gripper_obj: object,  # 夹爪对象
) -> dict[str, Any]:  # 返回选中的覆盖映射
    """Select the camera override matching the current robot components.

    Args:
        entry: Preset name used in validation errors.
        default: Default preset block.
        overrides: Normalized override blocks from the preset.
        manip_obj: Manipulator object used for integrated-gripper matching.
        gripper_obj: Gripper object used for modular-gripper matching.

    Returns:
        Selected override mapping.

    Raises:
        TypeError: When the selected override is not a mapping.
        ValueError: When no usable override or default block is available.
    """
    # 中文释义：选择与当前机器人组件匹配的相机覆盖。
    manip_id = normalize_camera_target_id(manip_obj, "manip")  # 机械臂规范化 id
    choice = None  # 初始化选择结果
    if hasattr(gripper_obj, "_registry_name"):  # 夹爪有注册名
        gripper_id = normalize_camera_target_id(gripper_obj, "gripper")  # 夹爪规范化 id
        choice = overrides.get(gripper_id)  # 按夹爪 id 查找覆盖
        if choice is None:  # 未命中
            canonical_id = normalize_camera_target_id(gripper_obj.__class__, gripper_id)  # 用类名再算一个规范 id
            if canonical_id != gripper_id:  # 规范 id 与实例 id 不同
                choice = overrides.get(canonical_id)  # 再按规范 id 查找
    if choice is None:  # 仍未命中
        choice = overrides.get(manip_id, default)  # 回退到机械臂 id 或默认块
    if not isinstance(choice, dict):  # 选择结果非映射
        raise TypeError(  # 抛类型错误
            f"Dynamic preset '{entry}' selected override must be a mapping.",  # 报错信息
        )  # 结束类型错误构造
    if not choice:  # 选择结果为空
        raise ValueError(  # 抛值错误
            "Dynamic preset must provide either a matching override or a "  # 报错信息前半
            "'default' block.",  # 报错信息后半
        )  # 结束值错误构造
    return choice  # 返回选中的覆盖


def normalize_quat_wxyz(quat: object) -> tuple[float, float, float, float]:  # 归一化 WXYZ 四元数
    """Return a finite normalized WXYZ quaternion.

    Args:
        quat: Quaternion-like value with four entries.

    Returns:
        Normalized WXYZ quaternion, or identity when the input norm is invalid.
    """
    # 中文释义：返回有限的归一化 WXYZ 四元数。
    quat_tensor = torch.as_tensor(quat, dtype=torch.float64).reshape(4)  # 输入转 float64 四元数
    quat_norm = torch.linalg.vector_norm(quat_tensor)  # 计算范数
    if not torch.isfinite(quat_norm).item() or float(quat_norm) <= 0.0:  # 范数无效或为零
        return (1.0, 0.0, 0.0, 0.0)  # 返回单位四元数
    return tuple(float(value) for value in (quat_tensor / quat_norm).tolist())  # 归一化并转为元组


__all__ = [  # 模块公开接口
    "dynamic_camera_overrides",  # 动态相机覆盖提取
    "dynamic_camera_targets",  # 动态相机目标生成
    "normalize_camera_target_id",  # 目标 id 规范化
    "normalize_quat_wxyz",  # 四元数归一化
    "parse_bimanual_camera_side",  # 双手侧标记解析
    "select_dynamic_camera_override",  # 动态覆盖选择
]  # 结束公开接口列表
