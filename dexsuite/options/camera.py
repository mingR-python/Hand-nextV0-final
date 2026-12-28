"""Configuration options for static and dynamic cameras in the environment."""
# 中文释义：环境中静态相机与动态相机的配置选项。

from __future__ import annotations  # 启用延迟注解求值

from dataclasses import dataclass, field  # 导入数据类装饰器与字段工厂

from dexsuite.utils.options_utils import load_config  # 导入读取配置文件的工具函数

from .options import Quat, ResHW, Vec3  # 导入四元数、分辨率、三维向量类型别名

_RENDER_MODALITIES: tuple[str, ...] = ("rgb", "depth", "segmentation", "normal")  # 相机支持的渲染模态集合


@dataclass(slots=True)  # 使用 slots 的数据类
class StaticCamOptions:  # 静态相机选项类：在世界坐标系中固定
    """Define a fixed camera in world coordinates.

    Attributes:
        pos: The (x, y, z) position of the camera in the world frame.
        lookat: The (x, y, z) point in the world frame the camera looks at.
        fov: The vertical field of view in degrees. Must be between 0 and 180.
        res: The (width, height) resolution of the camera image in pixels.
        gui: Whether Genesis should create a GUI visualization for this camera.
        near: Rendering near clipping distance in metres (not sensor minimum range).
        far: Rendering far clipping distance in metres.
    """
    # 中文释义：定义世界坐标中的固定相机，含位置、注视点、视场角、分辨率与裁剪面。

    pos: Vec3  # 相机位置 (x,y,z)，单位米
    lookat: Vec3  # 相机注视的世界坐标点
    fov: float = 55.0  # 竖直视场角（度，默认 55）
    res: ResHW = (224, 224)  # 图像分辨率（宽, 高），单位像素
    gui: bool = False  # 是否创建 Genesis GUI 可视化（默认 False）
    near: float = 0.1  # 渲染近裁剪距离（米，默认 0.1）
    far: float = 20.0  # 渲染远裁剪距离（米，默认 20）
    # 竖直俯视时，图像的向上方向需平行于桌面。
    up: Vec3 = (0.0, 0.0, 1.0)  # 图像向上方向（默认 +z，使俯视时与桌面平行）

    def __post_init__(self) -> None:  # 构造后校验视场角、分辨率、裁剪面与 gui 类型
        """Validate the camera's field of view and resolution."""
        # 中文释义：校验相机的视场角与分辨率。
        if not 0.0 < self.fov < 180.0:  # 若视场角不在 (0,180) 度内
            raise ValueError("StaticCamOptions.fov must be in (0, 180).")  # 报视场角错误
        if min(self.res) <= 0:  # 若分辨率任一维非正
            raise ValueError("StaticCamOptions.res must be positive integers.")  # 报分辨率错误
        if not 0.0 < self.near < self.far < float("inf"):  # 若裁剪距离不满足 0 < near < far 且有限
            raise ValueError("Camera clipping requires finite 0 < near < far.")  # 报裁剪面错误
        if not isinstance(self.gui, bool):  # 若 gui 不是布尔值
            raise TypeError("StaticCamOptions.gui must be a bool.")  # 报类型错误


@dataclass(slots=True)  # 使用 slots 的数据类
class DynamicCamOptions:  # 动态相机选项类：附着在机器人连杆上
    """Define a camera that is attached to a robot link.

    Offsets are specified in the coordinate frame of the attached link. If link
    is not provided, the camera will be attached to the manipulator's end_link
    by default during environment setup.

    Attributes:
        link: The name of the robot link to attach the camera to.
        pos_offset: The (x, y, z) position offset relative to the link's frame.
        quat_offset: The (w, x, y, z) orientation offset (quaternion) relative
            to the link's frame.
        fov: The vertical field of view in degrees. Must be between 0 and 180.
        res: The (width, height) resolution of the camera image in pixels.
        gui: Whether Genesis should create a GUI visualization for this camera.
        near: Rendering near clipping distance in metres (not sensor minimum range).
        far: Rendering far clipping distance in metres.
    """
    # 中文释义：定义附着在机器人连杆上的相机；偏移量在连杆坐标系中给出，未指定连杆时默认挂到末端。

    link: str | None = None  # 所附着的连杆名（默认 None，由环境设为末端连杆）
    pos_offset: Vec3 = (0.0, 0.0, 0.0)  # 相对连杆坐标系的位置偏移（米，默认原点）
    quat_offset: Quat = (1.0, 0.0, 0.0, 0.0)  # 相对连杆坐标系的姿态偏移四元数（WXYZ，默认单位四元数）
    fov: float = 60.0  # 竖直视场角（度，默认 60）
    res: ResHW = (224, 224)  # 图像分辨率（宽, 高），单位像素
    gui: bool = False  # 是否创建 Genesis GUI 可视化（默认 False）
    near: float = 0.1  # 渲染近裁剪距离（米，默认 0.1）
    far: float = 20.0  # 渲染远裁剪距离（米，默认 20）

    def __post_init__(self) -> None:  # 构造后校验视场角、分辨率、裁剪面与 gui 类型
        """Validate the camera's field of view and resolution."""
        # 中文释义：校验相机的视场角与分辨率。
        if not 0.0 < self.fov < 180.0:  # 若视场角不在 (0,180) 度内
            raise ValueError("DynamicCamOptions.fov must be in (0, 180).")  # 报视场角错误
        if min(self.res) <= 0:  # 若分辨率任一维非正
            raise ValueError("DynamicCamOptions.res must be positive integers.")  # 报分辨率错误
        if not 0.0 < self.near < self.far < float("inf"):  # 若裁剪距离不满足 0 < near < far 且有限
            raise ValueError("Camera clipping requires finite 0 < near < far.")  # 报裁剪面错误
        if not isinstance(self.gui, bool):  # 若 gui 不是布尔值
            raise TypeError("DynamicCamOptions.gui must be a bool.")  # 报类型错误


@dataclass(slots=True)  # 使用 slots 的数据类
class CamerasOptions:  # 相机总选项类：管理全部静态与动态相机
    """Configuration for all cameras and rendering modalities in the environment.

    This class manages both fixed (static) and robot-mounted (dynamic) cameras.
    It supports loading preset camera configurations from YAML files. If no
    cameras are specified, a default 'front' and 'wrist' camera are used.

    Note:
        String entries for static cameras are expanded into StaticCamOptions by
        loading presets from cameras.yaml. String entries for dynamic
        cameras are resolved by CameraSystem after the robot has been built.

    Attributes:
        static: A dictionary mapping camera names to StaticCamOptions or
            preset string keys. Defaults to a single 'front' camera.
        dynamic: A dictionary mapping camera names to DynamicCamOptions or
            preset string keys. Defaults to a single 'wrist' camera.
        modalities: A tuple of rendering modalities (e.g., 'rgb', 'depth') to
            generate for all cameras. 'rgb' is required.
    """
    # 中文释义：环境中所有相机与渲染模态的配置；支持从 YAML 载入预设，未指定时默认前视与腕部相机。

    static: dict[str, StaticCamOptions | str] = field(  # 静态相机映射：名称 -> 静态相机选项或预设字符串
        default_factory=lambda: {"front": "front"},  # 默认仅一个 front 相机
    )  # 字段定义结束
    dynamic: dict[str, DynamicCamOptions | str] = field(  # 动态相机映射：名称 -> 动态相机选项或预设字符串
        default_factory=lambda: {"wrist": "wrist_cam"},  # 默认仅一个 wrist 相机
    )  # 字段定义结束
    modalities: tuple[str, ...] = ("rgb",)  # 要生成的渲染模态元组（默认仅 rgb）

    def __post_init__(self) -> None:  # 构造后校验模态并展开静态相机预设
        """Validate modalities and expands camera presets from YAML."""
        # 中文释义：校验模态并展开 YAML 中的相机预设。
        self._validate_modalities()  # 校验渲染模态
        object.__setattr__(self, "static", self._expand_static_presets())  # 展开静态相机预设（slots 类需用 object.__setattr__ 赋值）
        self._validate_dynamic_entries()  # 校验动态相机条目类型

    def _validate_modalities(self) -> None:  # 校验模态：必须是字符串元组、取值合法且含 rgb
        if not isinstance(self.modalities, tuple):  # 若模态不是元组
            raise TypeError("CamerasOptions.modalities must be a tuple of strings.")  # 报类型错误
        for m in self.modalities:  # 逐个检查模态名
            if m not in _RENDER_MODALITIES:  # 若模态名不在允许集合中
                raise ValueError(  # 构造错误信息
                    f"Unknown modality '{m}'. Allowed: {_RENDER_MODALITIES}",  # 错误信息：未知模态及允许值
                )  # 结束 raise
        if "rgb" not in self.modalities:  # 若未包含 rgb
            raise ValueError("CamerasOptions.modalities must include 'rgb'.")  # 报必须包含 rgb 错误

    def _expand_static_presets(self) -> dict[str, StaticCamOptions]:  # 从 cameras.yaml 载入并展开静态相机预设
        cfg = load_config("cameras")  # 读取 cameras 配置
        if not isinstance(cfg, dict):  # 若配置不是映射
            raise TypeError("config/cameras.yaml must be a mapping.")  # 报配置类型错误
        static_cfg = cfg.get("static")  # 取出 static 段
        if not isinstance(static_cfg, dict):  # 若 static 段不是映射
            raise TypeError(  # 构造错误信息
                "'static' section missing or not a mapping in cameras.yaml.",  # 错误信息：缺少 static 段
            )  # 结束 raise

        expanded_static: dict[str, StaticCamOptions] = {}  # 展开后的静态相机字典
        for name, entry in list(self.static.items()):  # 遍历用户指定的静态相机条目
            if isinstance(entry, str):  # 若条目是预设字符串
                if entry not in static_cfg:  # 若预设名不在 static 段
                    raise ValueError(  # 构造错误信息
                        f"Static preset '{entry}' not found under 'static' "  # 错误信息第一行：预设未找到
                        "in cameras.yaml.",  # 错误信息第二行
                    )  # 结束 raise
                preset = static_cfg[entry]  # 取出预设定义
                if not isinstance(preset, dict):  # 若预设不是映射
                    raise TypeError(  # 构造错误信息
                        f"Static preset '{entry}' under 'static' in cameras.yaml "  # 错误信息第一行
                        "must be a mapping.",  # 错误信息第二行
                    )  # 结束 raise
                for k in ("pos", "lookat", "fov", "res"):  # 检查预设必需键
                    if k not in preset:  # 若缺少某个必需键
                        raise ValueError(  # 构造错误信息
                            f"Static preset '{entry}' is missing key '{k}'.",  # 错误信息：缺少该键
                        )  # 结束 raise
                expanded_static[name] = StaticCamOptions(  # 用预设参数构造静态相机选项
                    pos=tuple(preset["pos"]),  # 位置（转元组）
                    lookat=tuple(preset["lookat"]),  # 注视点（转元组）
                    fov=float(preset["fov"]),  # 视场角（转浮点）
                    res=tuple(preset["res"]),  # 分辨率（转元组）
                    gui=preset.get("gui", False),  # gui 标志，缺省 False
                    near=float(preset.get("near", 0.1)),  # 近裁剪面，缺省 0.1
                    far=float(preset.get("far", 20.0)),  # 远裁剪面，缺省 20
                    up=tuple(preset.get("up", (0.0, 0.0, 1.0))),  # 向上方向，缺省 +z
                )  # 构造结束
            elif isinstance(entry, StaticCamOptions):  # 若条目已是静态相机选项对象
                expanded_static[name] = entry  # 直接使用
            else:  # 否则类型不支持
                raise TypeError(  # 构造错误信息
                    f"CamerasOptions.static['{name}'] must be str or StaticCamOptions.",  # 错误信息：条目类型非法
                )  # 结束 raise
        return expanded_static  # 返回展开后的静态相机字典

    def _validate_dynamic_entries(self) -> None:  # 校验动态相机条目：只允许字符串或动态相机选项
        for name, entry in list(self.dynamic.items()):  # 遍历动态相机条目
            if isinstance(entry, (DynamicCamOptions, str)):  # 若类型合法
                continue  # 继续下一个
            raise TypeError(  # 构造错误信息
                f"CamerasOptions.dynamic['{name}'] must be str or DynamicCamOptions.",  # 错误信息：条目类型非法
            )  # 结束 raise
