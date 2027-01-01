"""从同一时刻的彩色图和深度图估计物体及放置区的三维中心。"""  # 模块文档字符串：三维中心估计

from __future__ import annotations  # 启用延迟注解求值

from dataclasses import dataclass  # 数据类装饰器

import numpy as np  # 数值计算库

from .layout import CLASSES, SHAPES  # 导入物体类别与形状定义

OBJECT_HUES = (((0, 9), (169, 179)), ((43, 78),), ((101, 128),))  # 三类物体的 HSV 色调区间（红/绿/蓝）
MAX_OBJECT_AREA = 600  # 形状+颜色模式下物体连通域面积上限（色槽板约 900+ 像素，会被排除）
TARGET_HUES = (((20, 39),), ((79, 99),), ((132, 167),))  # 三个放置区的 HSV 色调区间（黄/青/品红）


@dataclass(frozen=True)  # 不可变数据类
class Detection:  # 单个视觉检测结果
    """类别编号、世界系位置估计和像素外接框。"""  # 文档字符串：检测结果字段说明

    class_id: int  # 类别/形状编号
    position_m: tuple[float, float, float] | None  # 世界系位置（无深度时为 None）
    bbox_px: tuple[int, int, int, int]  # 像素外接框 (x, y, w, h)
    color_id: int = 0  # 颜色编号（旧流程默认 0，兼容原有调用）
    value: float = -1.0  # 颜色亮度（HSV V 的均值，0~255；用于深浅排序）
    hue: float = -1.0  # 颜色色调（HSV H 的均值，0~180；恢复时用于分离粘连物体）


def remember_visible_objects(marks: dict[int, Detection], observed: dict[int, Detection]) -> set[int]:  # 更新可见物体记忆
    """刷新有有效三维坐标的实例，并保留这一帧未能定位的实例记录。"""  # 文档字符串：刷新可见实例记忆
    valid = {key: item for key, item in observed.items() if item.position_m is not None}  # 筛选有有效位置的检测
    marks.update(valid)  # 用有效检测更新历史记录
    return set(valid)  # 返回本帧有效实例的键集合


def _blobs(hsv, ranges, min_area, extra_mask=None):  # 提取满足阈值的连通域
    import cv2  # 延迟导入 OpenCV（仅视觉处理时用到）

    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)  # 创建全零掩码
    for low, high in ranges:  # 遍历该类的每个色调区间
        mask |= cv2.inRange(hsv, (low, 105, 40), (high, 255, 255))  # 按 HSV 阈值生成掩码并合并
    if extra_mask is not None:  # 额外的空间约束（如高度）
        mask &= extra_mask.astype(np.uint8)  # 与高度掩码求交
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)  # 8 邻接连通域分析
    for label, (x, y, w, h, area) in enumerate(stats[1:], start=1):  # 遍历每个连通域（跳过背景 0）
        if area >= min_area and min(w, h) >= 4:  # 面积和宽高满足最小要求
            yield int(area), (int(x), int(y), int(w), int(h)), np.nonzero(labels == label)  # 返回面积、外接框与像素坐标


def _position(rows, cols, depth, intrinsics_inv, world_from_camera, near, far, half_height):  # 估计三维中心
    values = depth[rows, cols]  # 取出该区域所有像素的深度值
    valid = np.isfinite(values) & (values > near) & (values < far * 0.999)  # 筛选有效深度（有限且在视距内）
    if valid.sum() < max(8, 0.65 * len(values)):  # 有效点过少则放弃
        return None  # 返回无效

    # Genesis 深度沿光轴计量，投影使用像素中心和 OpenCV 相机轴约定。
    pixels = np.column_stack((cols[valid] + 0.5, rows[valid] + 0.5, np.ones(valid.sum())))  # 构建像素齐次坐标（中心加 0.5）
    camera_points = (pixels @ intrinsics_inv.T) * values[valid, None]  # 反投影到相机坐标系
    world = camera_points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]  # 变换到世界坐标系

    # 用表面高处的点减小侧壁的影响。物体半高来自场景的已知类别尺寸。
    top = np.quantile(world[:, 2], 0.90)  # 取世界 z 坐标 90 分位作为表面高度
    top_points = world[world[:, 2] >= top - 0.006]  # 取接近表面高度的点
    if len(top_points) < 4:  # 表面点不足则放弃
        return None  # 返回无效
    xy = np.median(top_points[:, :2], axis=0)  # 取表面点水平坐标中位数作为中心
    return float(xy[0]), float(xy[1]), float(top - half_height)  # 返回中心位置（z 减去半高得到物体中心）


def perceive(  # 识别物体与放置区
    rgb: np.ndarray,  # 彩色图
    depth: np.ndarray,  # 深度图
    intrinsics: np.ndarray,  # 相机内参
    extrinsics: np.ndarray,  # 相机外参
    *,  # 以下为仅关键字参数
    near: float,  # 近裁剪距离
    far: float,  # 远裁剪距离
) -> tuple[list[Detection], list[Detection]]:  # 返回物体与放置区检测列表
    """识别可见实例和放置区。缺深度或触到画面边缘时保留框并标记位置无效。"""  # 文档字符串：感知流程
    import cv2  # 延迟导入 OpenCV

    if rgb.shape != (*depth.shape, 3) or depth.ndim != 2:  # 彩色图与深度图网格不一致
        raise ValueError("彩色图和深度图必须具有相同的像素网格。")  # 报错
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)  # 彩色图转 HSV 空间
    intrinsics_inv = np.linalg.inv(intrinsics)  # 内参矩阵求逆
    world_from_camera = np.linalg.inv(extrinsics)  # 外参矩阵求逆得到相机到世界的变换

    def detect(hues, min_area, *, targets):  # 按色调区间检测实例
        results = []  # 初始化检测结果列表
        for class_id, ranges in enumerate(hues):  # 遍历每个类别的色调区间
            components = list(_blobs(hsv, ranges, min_area))  # 提取该类所有连通域
            if targets and components:  # 放置区只保留一个最大连通域
                components = [max(components, key=lambda item: item[0])]  # 按面积取最大
            for _, bbox, (rows, cols) in components:  # 遍历每个连通域
                x, y, w, h = bbox  # 解包外接框
                position = None  # 位置默认无效
                if 0 < x and 0 < y and x + w < depth.shape[1] and y + h < depth.shape[0]:  # 外接框完全在画面内
                    position = _position(  # 估计三维中心
                        rows, cols, depth, intrinsics_inv, world_from_camera,  # 像素、深度与相机参数
                        near, far, 0.0 if targets else CLASSES[class_id].height / 2,  # 放置区半高取 0，物体取类别半高
                    )  # 结束三维中心估计
                results.append(Detection(class_id, position, bbox))  # 记录检测结果
        return results  # 返回结果

    return detect(OBJECT_HUES, 17, targets=False), detect(TARGET_HUES, 55, targets=True)  # 分别检测物体与放置区


def _world_points(rows, cols, depth, intrinsics_inv, world_from_camera, near, far):  # 将像素反投影到世界系
    values = depth[rows, cols]  # 取像素深度
    valid = np.isfinite(values) & (values > near) & (values < far * 0.999)  # 有效深度掩码
    if valid.sum() < max(8, 0.65 * len(values)):  # 有效点不足
        return None  # 放弃
    pixels = np.column_stack((cols[valid] + 0.5, rows[valid] + 0.5, np.ones(valid.sum())))  # 像素齐次坐标
    camera_points = (pixels @ intrinsics_inv.T) * values[valid, None]  # 反投影到相机系
    return camera_points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]  # 变换到世界系


def _shape_and_position(rows, cols, depth, intrinsics_inv, world_from_camera, near, far):  # 判定形状并估计三维中心
    """俯视 RGB-D 下用顶面曲率与轮廓形态区分立方体/球体/圆柱体（含侧躺圆柱）。"""  # 文档字符串
    import cv2  # 延迟导入 OpenCV

    world = _world_points(rows, cols, depth, intrinsics_inv, world_from_camera, near, far)  # 反投影世界点
    if world is None or len(world) < 12:  # 有效点不足
        return None, None  # 无法判定

    top = np.quantile(world[:, 2], 0.90)  # 表面高度 90 分位
    top_points = world[world[:, 2] >= top - 0.008]  # 取表面附近的点
    if len(top_points) < 8:  # 表面点不足
        return None, None  # 无法判定
    xy = np.median(top_points[:, :2], axis=0)  # 表面中心水平坐标

    # 顶面主方向二次拟合：球体两个主轴都下弯，直立圆柱/立方体顶面接近平面，
    # 侧躺圆柱只在一个主方向上弯曲、另一个方向近似平直；判据与绕竖直轴的朝向无关。
    centered = top_points[:, :2] - xy  # 顶面点相对中心的水平偏移
    centered = centered - centered.mean(axis=0)  # 去均值后再做协方差
    covariance = centered.T @ centered / max(len(centered), 1)  # 水平协方差矩阵
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)  # 主方向分解
    order = np.argsort(eigenvalues)[::-1]  # 按方差从大到小排序
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]  # 最大值在首列
    scale = float(np.sqrt(max(eigenvalues[0], 1e-8)))  # 主方向尺度（防止拟合病态）
    u = centered @ eigenvectors[:, 0] / scale  # 主方向归一化坐标
    v = centered @ eigenvectors[:, 1] / scale  # 次方向归一化坐标
    design = np.column_stack((u ** 2, v ** 2, u * v, u, v, np.ones_like(u)))  # 二次曲面特征
    coef, *_ = np.linalg.lstsq(design, top_points[:, 2], rcond=None)  # 最小二乘拟合 z = a*u² + c*v² + ...
    curvature_u = float(coef[0] / scale ** 2)  # 主方向曲率系数（1/m）
    curvature_v = float(coef[1] / scale ** 2)  # 次方向曲率系数（1/m）
    strong_u = curvature_u < -8.0  # 主方向明显下弯
    strong_v = curvature_v < -8.0  # 次方向明显下弯
    domed = strong_u and strong_v  # 双轴下弯 → 球体
    lying = strong_u != strong_v  # 仅单轴下弯 → 侧躺圆柱

    # 轮廓形态：立方体俯视为四边形，球/直立圆柱俯视为圆或圆角多边形。
    mask = np.zeros(depth.shape, dtype=np.uint8)  # 当前实例掩码
    mask[rows, cols] = 255  # 填充掩码
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # 提取轮廓
    if not contours:  # 无轮廓
        return None, None  # 无法判定
    contour = max(contours, key=cv2.contourArea)  # 取最大轮廓
    area = cv2.contourArea(contour)  # 轮廓面积
    perimeter = cv2.arcLength(contour, True)  # 轮廓周长
    if area <= 0 or perimeter <= 0:  # 面积或周长无效
        return None, None  # 无法判定
    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)  # 多边形近似
    (_, _), radius = cv2.minEnclosingCircle(contour)  # 最小外接圆
    fill = area / (np.pi * radius * radius + 1e-9)  # 轮廓对圆的填充率

    if domed:  # 顶面双轴下弯 → 球体
        shape_id = 1  # 球体
    elif lying:  # 顶面仅单轴下弯 → 侧躺圆柱
        shape_id = 2  # 圆柱体
    elif len(approx) <= 4 and fill < 0.80:  # 顶面平整且轮廓为四边形 → 立方体
        shape_id = 0  # 立方体
    else:  # 顶面平整且轮廓近似圆 → 直立圆柱体
        shape_id = 2  # 圆柱体

    if shape_id == 2 and lying:  # 侧躺圆柱：顶面到中心的竖直距离为半径
        half_height = SHAPES[shape_id].size[0]  # 圆柱半径
    else:  # 其余情况按标称半高
        half_height = SHAPES[shape_id].height / 2  # 标称半高
    position = (float(xy[0]), float(xy[1]), float(top - half_height))  # 物体中心（表面高减去半高）
    return shape_id, position  # 返回形状编号与中心


def perceive_shape_shade(  # 形状 + 颜色深浅的感知入口
    rgb: np.ndarray,  # 彩色图
    depth: np.ndarray,  # 深度图
    intrinsics: np.ndarray,  # 相机内参
    extrinsics: np.ndarray,  # 相机外参
    *,  # 仅关键字参数
    near: float,  # 近裁剪
    far: float,  # 远裁剪
    table_z: float,  # 桌面高度（必须提供）
    hue_hint: int | None = None,  # 可选的色相提示（恢复时按颜色细分搜索）
) -> tuple[list[Detection], list[Detection]]:  # 返回物体检测（无视觉放置区）
    """用“桌面高度带 + 高饱和颜色”检测所有物体，再按几何判形状、按亮度记深浅。"""  # 文档字符串
    import cv2  # 延迟导入 OpenCV

    if rgb.shape != (*depth.shape, 3) or depth.ndim != 2:  # 尺寸校验
        raise ValueError("彩色图和深度图必须具有相同的像素网格。")  # 报错
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)  # 转 HSV
    intrinsics_inv = np.linalg.inv(intrinsics)  # 内参求逆
    world_from_camera = np.linalg.inv(extrinsics)  # 外参求逆

    height, width = depth.shape  # 图像尺寸
    grid_y, grid_x = np.mgrid[0:height, 0:width]  # 像素网格
    pixels = np.stack((grid_x + 0.5, grid_y + 0.5, np.ones_like(grid_x, dtype=float)), axis=-1)  # 齐次像素
    camera_points = (pixels @ intrinsics_inv.T) * depth[..., None]  # 反投影到相机系
    world = camera_points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]  # 世界坐标
    band = np.isfinite(depth) & (world[..., 2] > table_z + 0.008) & (world[..., 2] < table_z + 0.12)  # 桌面高度带
    colorful = (hsv[..., 1] > 80) & (hsv[..., 2] > 50)  # 高饱和、足够亮（排除白色/灰色/黑色机器人）
    if hue_hint is not None:  # 只保留与提示色相接近的像素
        hue_delta = np.abs(hsv[..., 0].astype(np.int16) - int(hue_hint))  # 色调差
        colorful &= np.minimum(hue_delta, 180 - hue_delta) <= 18  # 色相环上距离不超过 18
    mask = (band & colorful).astype(np.uint8)  # 合并掩码

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)  # 连通域
    objects = []  # 物体检测结果
    for label in range(1, count):  # 遍历连通域（跳过背景）
        x, y, w, h, area = stats[label]  # 外接框与面积
        if area < 60 or area > 1500 or min(w, h) < 6:  # 面积/宽高过滤
            continue  # 跳过噪点与大块
        if not (0 < x and 0 < y and x + w < width and y + h < height):  # 触边则不定位
            continue  # 跳过
        rows, cols = np.nonzero(labels == label)  # 该连通域的像素
        shape_id, position = _shape_and_position(  # 几何 + 深度判定形状
            rows, cols, depth, intrinsics_inv, world_from_camera, near, far,
        )
        if shape_id is None:  # 形状无法判定
            continue  # 跳过
        value = float(np.mean(hsv[rows, cols, 2]))  # 平均亮度（0~255）
        objects.append(Detection(  # 记录检测
            shape_id, position, (int(x), int(y), int(w), int(h)), 0, value, float(np.mean(hsv[rows, cols, 0])),
        ))
    return objects, []  # 视觉放置区由环境实体给出，不再按颜色检测
