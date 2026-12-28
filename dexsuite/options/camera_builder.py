"""Build camera option objects from direct camera arguments."""
# 中文释义：根据直接传入的相机参数构建相机选项对象。

from __future__ import annotations  # 启用延迟注解求值

from typing import Any  # 导入 Any 类型标注

from .camera import CamerasOptions  # 导入相机总选项类


# 根据对象或直接参数解析出相机选项
def build_camera_options(
    kw: dict[str, Any],  # 入参：归一化后的 ds.make 关键字字典
    existing: CamerasOptions | None,  # 入参：显式相机选项对象或 None
) -> CamerasOptions:  # 返回：用于构建环境的相机选项
    """Return camera options resolved from object or direct arguments.

    Args:
        kw: Normalized `ds.make` keyword arguments.
        existing: Explicit camera options object, or `None`.

    Returns:
        Camera options used to construct the environment.
    """
    # 中文释义：返回由对象或直接参数解析得到的相机选项。
    if "cameras" in kw and kw["cameras"] is None:  # 显式传入 cameras=None 表示不使用任何相机
        return CamerasOptions(  # 构造空的静态/动态相机映射
            static={},  # 静态相机为空
            dynamic={},  # 动态相机为空
            modalities=normalize_modalities(kw.get("modalities", ("rgb",))),  # 归一化渲染模态
        )  # 构造结束

    if isinstance(existing, CamerasOptions):  # 若已提供相机选项对象
        return existing  # 直接返回

    names = kw.get("cameras")  # 读取相机名称参数
    if names is None:  # 未指定时
        names = ("front", "wrist")  # 默认使用前视与腕部相机
    if not isinstance(names, (list, tuple)):  # 若名称不是列表/元组
        raise TypeError(  # 构造错误信息
            "cameras must be a list/tuple of names, e.g., ['front','wrist'].",  # 错误信息：名称须为列表/元组
        )  # 结束 raise

    modalities = normalize_modalities(kw.get("modalities", ("rgb",)))  # 归一化渲染模态
    static_map, dynamic_map = camera_maps_from_names(names)  # 把相机名拆分为静态与动态映射
    return CamerasOptions(static=static_map, dynamic=dynamic_map, modalities=modalities)  # 构造并返回相机选项


# 归一化相机模态名称
def normalize_modalities(modalities: Any) -> tuple[str, ...]:
    """Return normalized camera modality names.

    Args:
        modalities: Camera modality name or sequence of names.

    Returns:
        Tuple of modality names.

    Raises:
        TypeError: When modalities is not a string or sequence.
        ValueError: When RGB is not requested.
    """
    # 中文释义：返回归一化后的相机模态名称元组；只给字符串时包装为单元素元组，且必须包含 rgb。
    if isinstance(modalities, str):  # 若传入单个字符串
        modalities = (modalities,)  # 包装成单元素元组
    if not isinstance(modalities, (list, tuple)):  # 若既不是列表也不是元组
        raise TypeError("modalities must be a list/tuple (or a single string).")  # 报类型错误
    normalized = tuple(modalities)  # 转为元组
    if "rgb" not in normalized:  # 若未包含 rgb
        raise ValueError("modalities must include 'rgb'.")  # 报必须包含 rgb 错误
    return normalized  # 返回归一化模态元组


# 把公开相机名拆分为静态与动态相机预设映射
def camera_maps_from_names(
    names: tuple[str, ...] | list[str],  # 入参：相机名元组/列表
) -> tuple[dict[str, str], dict[str, str]]:  # 返回：(静态映射, 动态映射)
    """Split public camera names into static and dynamic camera maps.

    Args:
        names: Camera names requested through the direct API.

    Returns:
        Static and dynamic camera preset maps keyed by public camera name.
    """
    # 中文释义：返回以公开相机名为键的静态与动态相机预设映射。
    static_map: dict[str, str] = {}  # 静态相机映射
    dynamic_map: dict[str, str] = {}  # 动态相机映射
    for name in names:  # 遍历相机名
        if not isinstance(name, str):  # 若名称不是字符串
            raise TypeError(f"Camera name must be str, got {type(name)}")  # 报类型错误
        if name == "wrist":  # wrist 相机为动态相机
            dynamic_map["wrist"] = "wrist_cam"  # 映射为 wrist_cam 预设
        else:  # 其余为静态相机
            static_map[name] = name  # 以名称为键记录同名预设

    return static_map, dynamic_map  # 返回静态与动态映射


__all__ = ["build_camera_options", "camera_maps_from_names", "normalize_modalities"]  # 定义本模块对外公开的符号列表
