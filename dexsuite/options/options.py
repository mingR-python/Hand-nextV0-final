# 模块说明：DexSuite 选项共用的类型别名。
"""Common type aliases used across DexSuite options."""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

Vec3 = tuple[float, float, float]  # 三维向量类型别名（如位置，单位米）
Quat = tuple[float, float, float, float]  # 四元数类型别名（WXYZ 顺序）
ResHW = tuple[int, int]  # 图像分辨率类型别名（宽、高，单位像素）
