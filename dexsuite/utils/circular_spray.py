"""Measured progress for spraying a loose circle around a pane's centre."""
# 中文释义：度量围绕玻璃板中心喷涂松散圆环的进度。

from __future__ import annotations  # 启用延迟注解求值

import math  # 数学函数库

import numpy as np  # 数值计算库


class PaneSprayProgress:  # 面板喷涂进度跟踪器
    """Count actual spray reaching a closed pane, without a path-shape goal."""
    # 中文释义：统计实际落到已闭合面板上的喷涂，不设定路径形状目标。

    def __init__(self, *, minimum_steps=20):
        self.minimum_steps = int(minimum_steps)  # 达标所需最少喷涂步数
        self.steps = 0  # 当前有效喷涂步数计数

    def reset(self):
        self.steps = 0  # 重置步数计数

    def update(self, *, closed, active, hit_uv):
        if not closed:  # 面板未闭合时
            self.reset()  # 重置进度
            return  # 提前返回
        if not active:  # 喷头未激活时
            return  # 不计数
        hits = np.asarray(hit_uv, dtype=float).reshape(-1, 2)  # 命中点 UV 坐标转 (N,2) 数组
        if not np.isfinite(hits).all():  # 命中点含非有限值
            raise ValueError('Nonfinite measured pane spray intersection')  # 报错
        if len(hits) and np.any(np.all((hits >= 0.) & (hits <= 1.), axis=1)):  # 存在落在 [0,1] 范围内的有效命中点
            self.steps += 1  # 有效步数加一

    @property
    def success(self):
        return self.steps >= self.minimum_steps  # 步数达标即判定成功


class CircularSprayProgress:  # 圆环喷涂进度跟踪器
    """Count directions actually sprayed after the sash has been lowered.

    The nozzle's centre ray must aim in the central annulus and real spray rays
    must hit nearby glass. A stationary spray, line, or a circle elsewhere does
    not visit the full set of angular sectors. Radius and direction are free
    inside the generous annulus; this is not a precision tracing task.
    """
    # 中文释义：在窗扇放下后统计实际喷涂过的方向。喷嘴中心射线需指向中央圆环带，且真实喷射线需命中附近玻璃；静止喷涂、直线或画在别处的圆都无法覆盖全部角度扇区。

    def __init__(self, pane_size, *, radius_min=.07, radius_max=.14,
                 sectors=24, required_sectors=22, minimum_steps=24):
        self.pane_size = np.asarray(pane_size, dtype=float)  # 面板尺寸（米）
        self.radius_min = float(radius_min)  # 圆环内半径（米）
        self.radius_max = float(radius_max)  # 圆环外半径（米）
        self.required_sectors = int(required_sectors)  # 需覆盖的最少扇区数
        self.minimum_steps = int(minimum_steps)  # 达标所需最少步数
        self.visited = np.zeros(int(sectors), dtype=bool)  # 各角度扇区是否已被访问
        self.steps = 0  # 有效步数计数

    def reset(self):
        self.visited[:] = False  # 清空所有扇区访问标志
        self.steps = 0  # 重置步数计数

    def update(self, *, closed, active, axis_uv, hit_uv):
        if not closed:  # 窗扇未闭合
            self.reset()  # 重置进度
            return  # 提前返回
        if not active or axis_uv is None:  # 喷头未激活或中心轴无效
            return  # 不计数
        axis = (np.asarray(axis_uv, dtype=float).reshape(2) - .5) * self.pane_size  # 中心轴 UV 转面板中心坐标系偏移（米）
        hits = (np.asarray(hit_uv, dtype=float).reshape(-1, 2) - .5) * self.pane_size  # 命中点 UV 转面板中心坐标系（米）
        if not np.isfinite(axis).all() or not np.isfinite(hits).all():  # 轴或命中点含非有限值
            raise ValueError('Nonfinite measured circular spray intersection')  # 报错
        radius = float(np.linalg.norm(axis))  # 计算中心轴到面板中心的半径
        if not self.radius_min <= radius <= self.radius_max:  # 半径不在允许圆环带内
            return  # 不计数
        # Actual droplets, rather than the aim ray alone, must reach the glass
        # close to the intended circular stroke. The existing cone/splat model
        # determines the visible paint, without any synthetic target markings.
        # 中文释义：实际液滴（而非仅瞄准射线）必须落到靠近预期圆形轨迹的玻璃上；由现有锥形/飞溅模型决定可见油漆，不引入合成目标标记。
        if not len(hits) or not np.any(np.linalg.norm(hits-axis, axis=1) <= .05):  # 无命中点或命中点离中心轴过远
            return  # 不计数
        angle = math.atan2(float(axis[1]), float(axis[0])) % (2*math.pi)  # 计算中心轴方向角并归一化到 [0, 2π)
        sector = min(int(angle / (2*math.pi) * len(self.visited)), len(self.visited)-1)  # 角度映射到扇区索引并防越界
        self.visited[sector] = True  # 标记该扇区已访问
        self.steps += 1  # 有效步数加一

    @property
    def coverage(self):
        return float(self.visited.mean())  # 返回已覆盖扇区占比

    @property
    def success(self):
        return bool(self.visited.sum() >= self.required_sectors and self.steps >= self.minimum_steps)  # 扇区数与步数同时达标即成功


def spray_axis_uv(origin, direction, pane_position, pane_rotation, pane_size, *, near, far, face_offset=0.0005):
    """Intersect the actual nozzle axis with the same face as PaintCanvas."""
    # 中文释义：求喷嘴中心轴与 PaintCanvas 同一面的交点。
    origin = np.asarray(origin, dtype=float).reshape(3)  # 喷头原点 (3,)
    direction = np.asarray(direction, dtype=float).reshape(3).copy()  # 喷头方向 (3,)，复制以免被修改
    rotation = np.asarray(pane_rotation, dtype=float).reshape(3, 3)  # 面板旋转矩阵 (3,3)
    position = np.asarray(pane_position, dtype=float).reshape(3)  # 面板位置 (3,)
    if not all(np.isfinite(x).all() for x in (origin, direction, rotation, position)):  # 任一输入含非有限值
        raise ValueError('Nonfinite nozzle or pane pose')  # 报错
    length = np.linalg.norm(direction)  # 方向向量模长
    if length < 1e-9:  # 方向接近零向量
        return None  # 无有效交点
    direction /= length  # 归一化方向向量
    normal = rotation[:, 2]  # 面板法向量（旋转矩阵第三列）
    face = position + face_offset * normal  # 喷涂面中心（沿法向偏移微小量）
    denom = float(direction @ normal)  # 方向与法向点积（分母）
    if denom >= -1e-6:  # 射线与面板平行或朝外（不会穿入）
        return None  # 无交点
    distance = float((face-origin) @ normal) / denom  # 计算沿射线的交点距离
    if not near <= distance <= far:  # 交点距离超出 [near, far] 范围
        return None  # 无有效交点
    local = rotation.T @ (origin + distance*direction-face)  # 交点转面板本地坐标系
    uv = local[:2] / np.asarray(pane_size, dtype=float) + .5  # 本地坐标归一化为 UV（0~1）
    return uv if np.all((uv >= 0.) & (uv <= 1.)) else None  # UV 在面板内则返回，否则返回 None
