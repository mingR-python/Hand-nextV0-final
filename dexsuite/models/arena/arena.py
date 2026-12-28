"""Arena construction utilities.

This module builds a simple "arena" in a Genesis scene (plane, walls, and an
optional table) based on a YAML configuration. When a table is enabled, its MJCF
is materialized by recursively inlining MJCF <include file="..."> elements
and rewriting common file-bearing attributes (e.g. textures/meshes) to absolute
paths so the MJCF can be loaded robustly from any working directory.

The MJCF XML parsed here is expected to come from local, package-provided assets
or user-supplied files on disk (not from untrusted network inputs).
"""
# 模块功能：基于 YAML 配置在 Genesis 场景中搭建地面、墙壁与可选桌子的简单场景；加载桌子 MJCF 时会内联 include 并改写为绝对路径。

from __future__ import annotations  # 启用延迟注解求值

import logging  # 提供日志记录能力
from dataclasses import dataclass, field  # 提供数据类装饰器与字段工厂
from pathlib import Path  # 提供路径操作
from typing import Any  # 提供任意类型注解

import genesis as gs  # 导入 Genesis 仿真库
import yaml  # 导入 YAML 解析库

from dexsuite.utils.mjcf_utils import materialize_mjcf, package_path  # 导入 MJCF 内联物化与包内路径解析函数
from dexsuite.utils.models_utils import get_texture_paths  # 导入纹理路径解析函数

_logger = logging.getLogger(__name__)  # 创建本模块的日志记录器


def _package_path(package: str, *parts: str) -> Path:  # 解析指定包内的资源路径
    return package_path(package, *parts)  # 委托给通用包路径函数


def _arena_path(*parts: str) -> Path:  # 解析 arena 子包内的资源路径
    return _package_path("dexsuite.models.arena", *parts)  # 基于 arena 包名拼接路径


def _as_bool(x: object, *, ctx: str) -> bool:  # 将任意值严格校验为布尔
    if isinstance(x, bool):  # 本身是布尔
        return x  # 直接返回
    if x is None:  # 为 None
        raise TypeError(f"{ctx} must be a bool, got None.")  # 抛类型错误
    raise TypeError(f"{ctx} must be a bool, got {type(x).__name__}.")  # 其它类型抛类型错误


def _as_float(x: object, *, ctx: str) -> float:  # 将任意值严格校验为浮点
    if isinstance(x, bool):  # 布尔不允许隐式转浮点
        raise TypeError(f"{ctx} must be a float, got bool.")  # 抛类型错误
    try:  # 尝试转换
        return float(x)  # type: ignore[arg-type]  转为浮点（忽略类型检查）
    except (TypeError, ValueError) as e:  # 转换失败
        raise TypeError(f"{ctx} must be a float, got {type(x).__name__}.") from e  # 抛类型错误并保留原始异常


def _as_str(x: object, *, ctx: str) -> str:  # 将任意值严格校验为字符串
    if not isinstance(x, str):  # 非字符串
        raise TypeError(f"{ctx} must be a string, got {type(x).__name__}.")  # 抛类型错误
    return x  # 返回字符串


def _as_float_tuple(x: object, *, n: int, ctx: str) -> tuple[float, ...]:  # 校验为定长浮点元组
    if not isinstance(x, (list, tuple)) or len(x) != n:  # 非列表/元组或长度不符
        raise TypeError(f"{ctx} must be a length-{n} list/tuple.")  # 抛类型错误
    return tuple(_as_float(v, ctx=f"{ctx}[{i}]") for i, v in enumerate(x))  # 逐个元素转为浮点并打包为元组


def _no_extra_keys(d: dict[str, Any], *, allowed: set[str], ctx: str) -> None:  # 校验字典不允许出现额外键
    extra = set(d) - allowed  # 计算额外出现的键
    if extra:  # 存在未知键
        extra_s = ", ".join(sorted(extra))  # 未知键列表串
        allowed_s = ", ".join(sorted(allowed))  # 允许键列表串
        raise ValueError(f"{ctx} has unknown key(s): {extra_s}. Allowed: {allowed_s}.")  # 抛值错误


@dataclass(slots=True)
class PlaneConfig:  # 地面配置数据类
    """Configuration for the ground plane."""
    # 中文释义：地面（ground plane）的配置

    enabled: bool = True  # 是否启用地面（默认启用）
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)  # 地面中心位置（米，XYZ）
    material: str = "wood"  # 地面材质名

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, ctx: str) -> PlaneConfig:  # 从 YAML 映射解析地面配置
        """Parse a PlaneConfig from a YAML mapping.

        Args:
            raw: Raw mapping loaded from YAML.
            ctx: Context string used in validation errors.
        """
        # 中文释义：从 YAML 映射解析 PlaneConfig
        _no_extra_keys(raw, allowed={"enabled", "pos", "material"}, ctx=ctx)  # 校验只允许这些键
        enabled = _as_bool(raw.get("enabled", True), ctx=f"{ctx}.enabled")  # 解析 enabled 布尔
        pos = _as_float_tuple(  # 解析 pos 为三元素浮点元组
            raw.get("pos", (0.0, 0.0, 0.0)),  # 默认原点
            n=3,  # 需 3 个分量
            ctx=f"{ctx}.pos",  # 错误上下文
        )
        material = _as_str(raw.get("material", "wood"), ctx=f"{ctx}.material")  # 解析 material 字符串
        return cls(enabled=enabled, pos=(pos[0], pos[1], pos[2]), material=material)  # 构造并返回配置对象


@dataclass(slots=True)
class WallItem:  # 单块墙板规格数据类
    """Single wall panel specification."""
    # 中文释义：单块墙板的规格

    name: str  # 墙板名称
    pos: tuple[float, float, float]  # 墙板中心位置（米）
    quat: tuple[float, float, float, float]  # 墙板朝向四元数（w, x, y, z）
    size: tuple[float, float, float]  # 墙板尺寸（长、宽、高）

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, ctx: str) -> WallItem:  # 从 YAML 映射解析单块墙板
        """Parse a WallItem from a YAML mapping.

        Args:
            raw: Raw mapping loaded from YAML.
            ctx: Context string used in validation errors.
        """
        # 中文释义：从 YAML 映射解析 WallItem
        _no_extra_keys(raw, allowed={"name", "pos", "quat", "size"}, ctx=ctx)  # 校验只允许这些键
        name = _as_str(raw.get("name"), ctx=f"{ctx}.name")  # 解析 name 字符串
        pos = _as_float_tuple(raw.get("pos"), n=3, ctx=f"{ctx}.pos")  # 解析 pos 为三元素浮点元组
        quat = _as_float_tuple(raw.get("quat"), n=4, ctx=f"{ctx}.quat")  # 解析 quat 为四元素浮点元组
        size = _as_float_tuple(raw.get("size"), n=3, ctx=f"{ctx}.size")  # 解析 size 为三元素浮点元组
        return cls(  # 构造并返回墙板对象
            name=name,  # 名称
            pos=(pos[0], pos[1], pos[2]),  # 位置三元组
            quat=(quat[0], quat[1], quat[2], quat[3]),  # 四元数四元组
            size=(size[0], size[1], size[2]),  # 尺寸三元组
        )


@dataclass(slots=True)
class WallsConfig:  # 墙体集合配置数据类
    """Configuration for optional wall panels."""
    # 中文释义：可选墙板集合的配置

    enabled: bool = True  # 是否启用墙体（默认启用）
    default_rgba: tuple[float, float, float, float] = (0.82, 0.86, 0.90, 1.0)  # 墙板默认颜色 RGBA（归一化）
    items: tuple[WallItem, ...] = ()  # 墙板条目元组（默认空）

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, ctx: str) -> WallsConfig:  # 从 YAML 映射解析墙体集合配置
        """Parse a WallsConfig from a YAML mapping.

        Args:
            raw: Raw mapping loaded from YAML.
            ctx: Context string used in validation errors.
        """
        # 中文释义：从 YAML 映射解析 WallsConfig
        _no_extra_keys(raw, allowed={"enabled", "default_rgba", "items"}, ctx=ctx)  # 校验只允许这些键
        enabled = _as_bool(raw.get("enabled", True), ctx=f"{ctx}.enabled")  # 解析 enabled 布尔
        default_rgba = _as_float_tuple(  # 解析 default_rgba 为四元素浮点元组
            raw.get("default_rgba", (0.82, 0.86, 0.90, 1.0)),  # 默认颜色
            n=4,  # 需 4 个分量（RGBA）
            ctx=f"{ctx}.default_rgba",  # 错误上下文
        )
        items_raw = raw.get("items", [])  # 读取 items 原始列表
        if items_raw is None:  # 显式给了 null
            items_raw = []  # 视为空列表
        if not isinstance(items_raw, list):  # 非列表
            raise TypeError(f"{ctx}.items must be a list of mappings.")  # 抛类型错误
        items = tuple(  # 逐条解析墙板为元组
            WallItem.from_dict(item, ctx=f"{ctx}.items[{i}]")  # 解析单个墙板条目
            for i, item in enumerate(items_raw)  # 遍历原始条目
        )
        return cls(enabled=enabled, default_rgba=default_rgba, items=items)  # 构造并返回配置对象


@dataclass(slots=True)
class TableConfig:  # 桌子配置数据类
    """Configuration for the optional MJCF table."""
    # 中文释义：可选 MJCF 桌子的配置

    enabled: bool = True  # 是否启用桌子（默认启用）
    file: str = "assets/vention_table/ventionTable.xml"  # 桌子 MJCF 文件路径
    height: float = 0.0  # 桌子高度（米）
    pos: tuple[float, float, float] = (0.40, 0.0, 0.0)  # 桌子位置（米）
    euler_deg: tuple[float, float, float] = (0.0, 0.0, 90.0)  # 桌子欧拉角（度）

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, ctx: str) -> TableConfig:  # 从 YAML 映射解析桌子配置
        """Parse a TableConfig from a YAML mapping.

        Args:
            raw: Raw mapping loaded from YAML.
            ctx: Context string used in validation errors.
        """
        # 中文释义：从 YAML 映射解析 TableConfig
        _no_extra_keys(  # 校验只允许这些键
            raw,  # 原始映射
            allowed={"enabled", "file", "height", "pos", "euler_deg"},  # 允许的键
            ctx=ctx,  # 错误上下文
        )
        enabled = _as_bool(raw.get("enabled", True), ctx=f"{ctx}.enabled")  # 解析 enabled 布尔
        file = _as_str(raw.get("file", cls.file), ctx=f"{ctx}.file")  # 解析 file 字符串（默认取类属性）
        height = _as_float(raw.get("height", 0.0), ctx=f"{ctx}.height")  # 解析 height 浮点
        pos = _as_float_tuple(raw.get("pos", cls.pos), n=3, ctx=f"{ctx}.pos")  # 解析 pos 为三元素元组
        euler = _as_float_tuple(  # 解析 euler_deg 为三元素浮点元组
            raw.get("euler_deg", cls.euler_deg),  # 默认取类属性
            n=3,  # 需 3 个分量
            ctx=f"{ctx}.euler_deg",  # 错误上下文
        )
        return cls(  # 构造并返回配置对象
            enabled=enabled,  # 是否启用
            file=file,  # 文件路径
            height=height,  # 高度
            pos=(pos[0], pos[1], pos[2]),  # 位置三元组
            euler_deg=(euler[0], euler[1], euler[2]),  # 欧拉角三元组
        )


@dataclass(slots=True)
class ArenaConfig:  # 顶层场景配置数据类
    """Top-level arena configuration parsed from YAML."""
    # 中文释义：从 YAML 解析的顶层场景配置

    plane: PlaneConfig = field(default_factory=PlaneConfig)  # 地面配置（默认构造）
    walls: WallsConfig = field(default_factory=WallsConfig)  # 墙体配置（默认构造）
    table: TableConfig = field(default_factory=TableConfig)  # 桌子配置（默认构造）

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, ctx: str) -> ArenaConfig:  # 从 YAML 映射解析顶层场景配置
        """Parse an ArenaConfig from a YAML mapping.

        Args:
            raw: Raw mapping loaded from YAML.
            ctx: Context string used in validation errors.
        """
        # 中文释义：从 YAML 映射解析 ArenaConfig
        _no_extra_keys(raw, allowed={"plane", "walls", "table"}, ctx=ctx)  # 校验只允许这些键
        plane = PlaneConfig.from_dict(raw.get("plane", {}) or {}, ctx=f"{ctx}.plane")  # 解析 plane 子配置
        walls = WallsConfig.from_dict(raw.get("walls", {}) or {}, ctx=f"{ctx}.walls")  # 解析 walls 子配置
        table = TableConfig.from_dict(raw.get("table", {}) or {}, ctx=f"{ctx}.table")  # 解析 table 子配置
        return cls(plane=plane, walls=walls, table=table)  # 构造并返回顶层配置


class Arena:  # 场景构建器类
    """Arena builder that adds plane, walls, and table to a scene."""
    # 中文释义：向场景添加地面、墙体与桌子的构建器

    def __init__(self, scene: gs.Scene, yaml_path: str | Path | None = None) -> None:  # 构造器：接收场景与可选 YAML 路径
        """Initialize the object.

        Args:
        scene: Genesis scene to add arena components to.
        yaml_path: Path to a custom arena YAML file, or `None` to load the default. Defaults to None.
        """
        # 中文释义：初始化对象；scene 为要添加组件的 Genesis 场景，yaml_path 为自定义 YAML 路径或 None。
        self.scene = scene  # 保存目标场景
        self.plane_ent = None  # 地面实体句柄（初始为空）
        self.wall_ents: list[Any] = []  # 墙体实体句柄列表（初始为空）
        self.table_ent = None  # 桌子实体句柄（初始为空）

        yaml_file = Path(yaml_path) if yaml_path else _arena_path("arena.yaml")  # 有自定义路径则用之，否则用默认 arena.yaml

        try:  # 尝试加载 YAML
            raw = yaml.safe_load(yaml_file.read_text(encoding="utf-8")) or {}  # 读取并安全解析 YAML（空则空字典）
        except FileNotFoundError as err:  # 文件不存在
            raise FileNotFoundError(f"Arena YAML not found: {yaml_file}") from err  # 抛文件未找到异常
        except (OSError, yaml.YAMLError) as e:  # 读取或解析失败
            raise ValueError(f"Error loading or parsing {yaml_file}: {e}") from e  # 抛值错误并保留原异常

        if not isinstance(raw, dict):  # 顶层必须是映射
            raise TypeError(f"Arena YAML must be a mapping at top-level: {yaml_file}")  # 抛类型错误

        self.cfg = raw  # 保存原始配置字典
        self.config = ArenaConfig.from_dict(raw, ctx=f"{yaml_file}")  # 解析为结构化配置对象

        # Get table height for global z-shift. Default to 0 if no table.
        # 中文释义：获取桌子高度用于全局 Z 偏移；无桌子则默认 0
        self._table_h = (  # 计算桌子高度（用于把桌面抬到 z=0）
            float(self.config.table.height) if self.config.table.enabled else 0.0  # 启用桌子取高度，否则 0
        )

        self._build_plane()  # 构建地面
        self._build_walls()  # 构建墙体
        self._build_table()  # 构建桌子

    def _shift_z(self, z: float) -> float:  # 应用全局负偏移使桌面处于 z=0
        """Apply global negative offset so table-top sits at z = 0."""
        # 中文释义：应用全局负偏移，使桌面顶部位于 z=0
        return z - self._table_h  # 减去桌子高度做整体下移

    def _build_plane(self) -> None:  # 构建地面平面
        """Builds the ground plane."""
        # 中文释义：构建地面
        cfg = self.config.plane  # 取地面配置
        if not cfg.enabled:  # 未启用
            return  # 直接返回

        pos = [float(value) for value in cfg.pos]  # 位置转浮点列表
        pos[2] = self._shift_z(pos[2])  # 对 Z 分量做全局偏移

        material = cfg.material  # 取材质名
        try:  # 尝试解析材质纹理
            texture = get_texture_paths(f"floor/{material}")  # 获取该地板材质的纹理路径
            diffuse = texture.get("diffuse")  # 取漫反射纹理路径
            roughness = texture.get("roughness")  # 取粗糙度纹理路径
            surface = gs.surfaces.Default(  # 构造默认表面
                diffuse_texture=(  # 漫反射纹理（无则 None）
                    None  # 无漫反射纹理时用空
                    if diffuse is None  # 判断是否缺省
                    else gs.textures.ImageTexture(image_path=diffuse)  # 有则构建图像纹理
                ),
                roughness_texture=(  # 粗糙度纹理（无则 None）
                    None  # 无粗糙度纹理时用空
                    if roughness is None  # 判断是否缺省
                    else gs.textures.ImageTexture(image_path=roughness)  # 有则构建图像纹理
                ),
                vis_mode="visual",  # 可视化模式
            )
        except FileNotFoundError as err:  # 材质文件缺失
            _logger.warning(  # 记录警告
                "Could not find floor material '%s'. "  # 提示找不到材质
                "Falling back to grey plane. Error: %s",  # 回退为灰色平面
                material,  # 材质名
                err,  # 错误对象
            )
            surface = gs.surfaces.Default(color=(0.5, 0.5, 0.5, 1.0))  # 回退灰色表面

        self.plane_ent = self.scene.add_entity(  # 添加地面实体并保存句柄
            morph=gs.morphs.Plane(  # 使用平面几何体
                pos=tuple(pos),  # 位置
                normal=(0, 0, 1),  # 法线朝上
            ),
            surface=surface,  # 应用表面材质
        )

    def _build_walls(self) -> None:  # 构建六面视觉墙板
        """Instantiate the six visual wall panels declared in arena.yaml."""
        # 中文释义：实例化 arena.yaml 中声明的墙板
        cfg = self.config.walls  # 取墙体配置
        if not cfg.enabled:  # 未启用
            return  # 直接返回

        # Get the final Z position of the plane to build walls on top of it
        # 中文释义：取地面最终 Z 位置，以便把墙建在地面之上
        plane_base_z = (  # 地面基础 Z 坐标
            float(self.config.plane.pos[2]) if self.config.plane.enabled else 0.0  # 启用地面取 pos.z，否则 0
        )
        final_plane_z = self._shift_z(plane_base_z)  # 应用全局偏移后的地面 Z

        rgba = tuple(cfg.default_rgba)  # 默认墙颜色 RGBA 元组
        surface = gs.surfaces.Default(color=rgba)  # 构造单色表面

        for item in cfg.items:  # 遍历每块墙板
            pos = list(item.pos)  # 位置转列表
            quat = tuple(item.quat)  # 四元数转元组
            size = list(item.size)  # 尺寸转列表

            # size[1] is the wall height.
            # 中文释义：size[1] 为墙高
            half_height = float(size[1]) / 2  # 半高

            # Center the wall vertically so its bottom is flush with the plane
            # 中文释义：将墙在竖直方向居中，使墙底贴合地面
            pos[2] = final_plane_z + half_height  # 墙中心 Z = 地面 Z + 半高

            morph = gs.morphs.Box(  # 使用盒子几何体
                pos=tuple(pos),  # 位置
                quat=quat,  # 朝向
                size=tuple(size),  # 尺寸
                visualization=True,  # Visual-only, no collision  仅视觉、无碰撞
                fixed=True,  # 固定不参与动力学
            )
            self.wall_ents.append(self.scene.add_entity(morph, surface=surface))  # 添加墙体实体并入列表

    def _build_table(self) -> None:  # 从 MJCF 文件构建桌子
        """Builds the vention table from its MJCF file."""
        # 中文释义：从其 MJCF 文件构建 vention 桌子
        cfg = self.config.table  # 取桌子配置
        if not cfg.enabled:  # 未启用
            return  # 直接返回

        # Path to the MuJoCo XML (can be overridden in arena.yaml)
        # 中文释义：MuJoCo XML 路径（可在 arena.yaml 中覆盖）
        table_path = Path(cfg.file)  # 构造路径对象

        # Resolve path relative to this file (arena.py)
        # 中文释义：相对本文件（arena.py）解析路径
        if not table_path.is_absolute():  # 是相对路径
            table_path = _arena_path(*table_path.parts).resolve()  # 转成包内绝对路径并规范化

        if not table_path.exists():  # 文件不存在
            _logger.error("Table XML file not found: %s", table_path)  # 记录错误
            return  # 直接返回

        merged = materialize_mjcf(table_path)  # 物化 MJCF（内联 include 并改写路径）
        pos = (cfg.pos[0], cfg.pos[1], self._shift_z(cfg.pos[2]))  # 桌子位置（Z 做全局偏移）
        try:  # 尝试加载 MJCF 实体
            self.table_ent = self.scene.add_entity(  # 添加桌子实体并保存句柄
                gs.morphs.MJCF(file=str(merged), pos=pos, euler=tuple(cfg.euler_deg)),  # 使用 MJCF 几何体并设置位姿
            )
            self.table = self.table_ent  # 额外保存桌子引用别名
        except (OSError, ValueError, TypeError, RuntimeError):  # 加载失败的各种可能异常
            _logger.exception("Failed to load table MJCF from %s", table_path)  # 记录异常堆栈
