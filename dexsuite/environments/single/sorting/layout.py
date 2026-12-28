"""定义演示物体、放置区和桌面的随机采样规则。"""  # 模块文档字符串：采样规则定义

from __future__ import annotations  # 启用延迟注解求值

from collections.abc import Callable  # 可调用对象抽象基类
from dataclasses import dataclass  # 数据类装饰器
from math import hypot  # 计算欧氏距离（平方和开方）

import numpy as np  # 数值计算库


@dataclass(frozen=True)  # 不可变数据类
class ObjectSpec:  # 定义单类物体的规格
    label: str  # 类别中文名
    size: tuple[float, ...]  # 形状尺寸（边长或半径）
    height: float  # 物体高度（米）
    footprint: float  # 占地半径（米）
    color: tuple[float, float, float]  # RGB 颜色


CLASSES = (  # 三类别物体规格定义
    ObjectSpec("立方体", (0.050, 0.050, 0.050), 0.050, hypot(0.025, 0.025), (0.93, 0.06, 0.12)),  # 立方体：半对角占地
    ObjectSpec("球体", (0.027,), 0.054, 0.027, (0.08, 0.87, 0.17)),  # 球体：半径占地
    ObjectSpec("圆柱体", (0.026, 0.056), 0.056, 0.026, (0.10, 0.24, 0.95)),  # 圆柱体：半径占地
)  # 结束三类别规格定义
INSTANCES_PER_CLASS = 2  # 旧三类别任务（CLASSES）的每类实例数；新场景用 INSTANCES_PER_SHAPE，勿混用
OBJECTS = tuple(spec for spec in CLASSES for _ in range(INSTANCES_PER_CLASS))  # 展平的物体规格序列（每类重复）
TARGET_XY = np.array(((0.57, -0.28), (0.57, 0.0), (0.57, 0.28)))  # 三个放置区中心桌面坐标
TARGET_COLORS = ((0.95, 0.76, 0.04), (0.06, 0.86, 0.91), (0.94, 0.07, 0.80))  # 放置区颜色（黄/青/品红）
TARGET_HALF_SIZE = 0.055  # 放置区默认半边长（米）
TARGET_THICKNESS = 0.004  # 放置区厚度（米）
BASE_CLEARANCE = 0.19  # 机械臂基座周围禁止摆放物体的净空半径（米）
SPAWN_GAP = 0.027  # 物体之间或物体与放置区之间的最小间隙（米）

ReachCheck = Callable[[float, float], bool]  # 可达性检查函数类型别名


@dataclass(frozen=True)  # 不可变数据类
class ShapeSpec:  # 只描述几何形状，不含颜色
    label: str  # 形状中文名
    size: tuple[float, ...]  # 形状尺寸（边长或半径/高度）
    height: float  # 物体高度（米）
    footprint: float  # 占地半径（米）


@dataclass(frozen=True)  # 不可变数据类
class ColorSpec:  # 只描述颜色，不含几何
    label: str  # 颜色中文名
    rgb: tuple[float, float, float]  # 材质 RGB
    hues: tuple[tuple[int, int], ...]  # HSV 色调区间（可能跨 0 度，故为多段）


SHAPES = (  # 三种几何形状（与 CLASSES 的几何一致）
    ShapeSpec("立方体", (0.050, 0.050, 0.050), 0.050, hypot(0.025, 0.025)),  # 立方体
    ShapeSpec("球体", (0.027,), 0.054, 0.027),  # 球体
    ShapeSpec("圆柱体", (0.026, 0.056), 0.056, 0.026),  # 圆柱体
)
SHADE_LEVELS = (0.35, 0.65, 0.95)  # 三档亮度（HSV V）：深 / 中 / 浅
# 形状↔明度的分配种子。必须固定：原来 _setup_scene 用无种子 default_rng()，
# 同一个 layout_seed 在不同进程里会得到不同的 object_slots，
# 导致 slot_order_ok 与配对审计不可比。固定后「同 layout_seed ⇒ 同明度分配」。
SHADE_ASSIGNMENT_SEED = 20261226
SHADE_LABELS = ("深", "中", "浅")  # 由深到浅的中文标签
SHADE_TAGS = ("D", "M", "L")  # 由深到浅的 ASCII 短标签
INSTANCES_PER_SHAPE = 3  # 每个形状 3 件
SHAPE_COLOR_COMBOS = tuple(  # 新场景的（形状, 深浅槽）组合；名称沿用旧版，实际不含颜色，颜色按随机色相生成
    (shape_id, instance)  # 每个组合
    for shape_id in range(len(SHAPES))  # 遍历形状
    for instance in range(INSTANCES_PER_SHAPE)  # 每个形状 3 件
)


def combo_label(shape_id: int, slot: int) -> str:  # 组合的可读标签
    return f"{SHADE_LABELS[slot]}{SHAPES[shape_id].label}"  # 如“深立方体”


def combo_tag(shape_id: int, slot: int) -> str:  # 供 OpenCV 绘制的 ASCII 短标签
    shape_tags = ("C", "S", "Y")  # 立方体/球体/圆柱体首字母
    return f"{SHADE_TAGS[slot]}-{shape_tags[shape_id]}"  # 如“D-C”“L-S”


def sample_shape_color_objects(  # 为形状×实例组合采样桌面位置
    rng: np.random.Generator,
    area: SamplingArea,
    reachable: ReachCheck,
    *,
    target_extents: tuple[float, float] = (TARGET_HALF_SIZE, TARGET_HALF_SIZE),
    colors_per_shape: int = INSTANCES_PER_SHAPE,
) -> np.ndarray:
    """按形状×实例组合在桌面内采样位置，并保证物体间与放置区净空。"""
    combos = SHAPE_COLOR_COMBOS  # 形状优先展开的实体清单
    footprints = [SHAPES[shape_id].footprint for shape_id, _ in combos]  # 每个组合的占地半径
    positions = np.empty((len(combos), 2), dtype=np.float64)  # 预分配位置数组
    for index, (shape_id, _) in enumerate(combos):  # 逐件采样
        min_distances = [footprints[index] + footprints[j] + SPAWN_GAP for j in range(index)]  # 与已放物体的最小间距
        for xy in rng.uniform(area.low, area.high, size=(500, 2)):  # 随机候选点
            if not area.contains(xy, footprints[index]):  # 占地越界
                continue  # 跳过
            if np.linalg.norm(xy - area.center) < BASE_CLEARANCE + footprints[index]:  # 离基座太近
                continue  # 跳过
            offset = np.maximum(np.abs(TARGET_XY - xy) - target_extents, 0.0)  # 与放置区的越界量
            if np.any(np.linalg.norm(offset, axis=1) < footprints[index] + SPAWN_GAP):  # 离放置区太近
                continue  # 跳过
            if np.any(np.linalg.norm(positions[:index] - xy, axis=1) < min_distances):  # 与已放物体太近
                continue  # 跳过
            if reachable(*xy):  # 机械臂可达
                positions[index] = xy  # 记录位置
                break  # 找到即退出
        else:  # 候选点全部不满足
            raise RuntimeError(f"无法为第 {index + 1} 件组合物体找到满足约束的位置。")  # 报错
    return positions  # 返回位置数组


@dataclass(frozen=True)  # 不可变数据类
class SamplingArea:  # 描述物体采样的有效区域
    center: tuple[float, float]  # 区域中心（机械臂基座）
    low: tuple[float, float]  # 矩形区域下界
    high: tuple[float, float]  # 矩形区域上界
    radius: float  # 圆形可达半径

    def contains(self, xy: np.ndarray, margin: float = 0.0) -> bool:  # 判断点是否在采样区域内
        """检查占地边缘是否同时满足圆形边界和矩形边界。"""  # 文档字符串：圆边界与矩形边界检查
        return bool(  # 返回是否同时在圆内和矩形内
            np.linalg.norm(xy - self.center) + margin <= self.radius  # 中心距 + 边缘 ≤ 半径
            and np.all(xy - margin >= self.low)  # 下边界不越界
            and np.all(xy + margin <= self.high)  # 上边界不越界
        )  # 结束区域判定


def measure_radius(  # 测量工作空间可达半径
    center: tuple[float, float],  # 区域中心
    low: tuple[float, float],  # 矩形下界
    high: tuple[float, float],  # 矩形上界
    reachable: ReachCheck,  # 可达性检查函数
) -> float:  # 返回可达半径
    """从外向内检查间距至多两厘米的网格点，返回最远可达点的水平距离。"""  # 文档字符串：返回最远可达距离
    axes = [  # 在 x、y 方向各生成间距约 2 厘米的采样轴
        np.linspace(lo, hi, int(np.ceil((hi - lo) / 0.02)) + 1)  # 每轴均匀取点
        for lo, hi in zip(low, high)  # 遍历两个坐标轴
    ]  # 结束采样轴列表
    grid = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)  # 生成二维网格点并展平
    distances = np.linalg.norm(grid - center, axis=1)  # 计算每个网格点到中心的距离
    for index in np.argsort(-distances, kind="stable"):  # 按距离从远到近排序
        if reachable(*grid[index]):  # 若该点可达
            return float(distances[index])  # 返回该点的距离作为可达半径
    raise RuntimeError("工作空间内未找到可达的桌面位置。")  # 找不到则报错


def sample_objects(  # 采样物体摆放位置
    rng: np.random.Generator,  # 随机数生成器
    area: SamplingArea,  # 采样区域
    reachable: ReachCheck,  # 可达性检查函数
    *,  # 以下为仅关键字参数
    target_extents: tuple[float, float] = (TARGET_HALF_SIZE, TARGET_HALF_SIZE),  # 放置区半尺寸
    instances_per_class: int = INSTANCES_PER_CLASS,  # 每类物体数量
) -> np.ndarray:  # 返回物体位置数组
    """在桌面内按类别采样物体中心，并按占地尺寸留出净空。"""  # 文档字符串：采样本体位置
    objects = tuple(spec for spec in CLASSES for _ in range(instances_per_class))  # 展平物体规格序列
    positions = np.empty((len(objects), 2), dtype=np.float64)  # 预分配位置数组
    for index, spec in enumerate(objects):  # 逐件采样位置
        min_distances = [spec.footprint + other.footprint + SPAWN_GAP for other in objects[:index]]  # 与已放置物体的最小间距
        for xy in rng.uniform(area.low, area.high, size=(500, 2)):  # 在区域内随机采样 500 个候选点
            if not area.contains(xy, spec.footprint):  # 占地越界则跳过
                continue  # 跳过越界候选点
            if np.linalg.norm(xy - area.center) < BASE_CLEARANCE + spec.footprint:  # 离基座太近则跳过
                continue  # 跳过基座附近候选点
            offset = np.maximum(np.abs(TARGET_XY - xy) - target_extents, 0.0)  # 计算与各放置区的越界量
            if np.any(np.linalg.norm(offset, axis=1) < spec.footprint + SPAWN_GAP):  # 离放置区太近则跳过
                continue  # 跳过放置区附近候选点
            if np.any(np.linalg.norm(positions[:index] - xy, axis=1) < min_distances):  # 与已放物体太近则跳过
                continue  # 跳过与已放物体过近的候选点
            if reachable(*xy):  # 该点机械臂可达
                positions[index] = xy  # 记录该位置
                break  # 找到即退出候选循环
        else:  # 500 个候选都不满足
            raise RuntimeError(f"无法为第 {index + 1} 件物体找到满足约束的位置。")  # 报错
    return positions  # 返回所有物体位置
