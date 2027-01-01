"""Provide torch-based axis-aligned bounding boxes.

Bounds are stored as float32 tensors and support batched `(B, 3)` or unbatched `(3,)` shapes. Coordinate values are expressed in the caller's frame, with transform helpers producing world-frame boxes when given base poses.
"""
# 中文释义：提供基于 torch 的轴对齐包围盒。边界以 float32 张量存储，支持批量 (B,3) 或非批量 (3,) 形状；坐标在调用方坐标系中表达，变换辅助函数在给定基座位姿时产出世界系包围盒。

from __future__ import annotations  # 启用延迟注解求值

from collections.abc import Iterable, Sequence  # 可迭代/序列抽象基类
from dataclasses import dataclass  # 数据类装饰器

import torch  # PyTorch 张量计算库

from dexsuite.utils.globals import get_device  # 导入全局设备获取函数
from dexsuite.utils.orientation_utils import quat_to_rotmat_wxyz_torch  # 导入四元数转旋转矩阵函数

TensorLike = Sequence[float] | torch.Tensor  # 张量或序列类型别名


@dataclass(frozen=True)  # 不可变数据类
class AABB:  # 轴对齐包围盒
    """Represent an axis-aligned bounding box backed by torch tensors.

    Bounds are normalized so `lo <= hi` elementwise. Methods preserve batching whenever inputs are batched.

    Attributes:
        lo: Lower bounds as a float32 tensor shaped `(3,)` or `(B, 3)`.
        hi: Upper bounds as a float32 tensor shaped `(3,)` or `(B, 3)`.
    """
    # 中文释义：以 torch 张量为底层的轴对齐包围盒；边界归一化为逐元素 lo <= hi，方法在输入批量时保留批处理。

    min: torch.Tensor  # 下界张量
    max: torch.Tensor  # 上界张量
    device: torch.device  # 所在设备

    @staticmethod  # 静态方法
    def from_lists(lo: Iterable[float], hi: Iterable[float]) -> AABB:  # 由序列创建 AABB
        """Create an AABB from Python lists/iterables.

        Args:
            lo: Value (x, y, z) lower bounds.
            hi: Value (x, y, z) upper bounds.

        Returns:
            AABB: A new AABB instance with min/max on the default device.
        """
        # 中文释义：由 Python 列表/可迭代对象创建 AABB。
        dev = get_device()  # 取全局设备
        lo_t = torch.as_tensor(lo, dtype=torch.float32, device=dev).reshape(3)  # 下界转 (3,) float32
        hi_t = torch.as_tensor(hi, dtype=torch.float32, device=dev).reshape(3)  # 上界转 (3,) float32
        return AABB(  # 构造 AABB
            min=torch.minimum(lo_t, hi_t),  # 逐元素取小为下界
            max=torch.maximum(lo_t, hi_t),  # 逐元素取大为上界
            device=dev,  # 记录设备
        )  # 结束 AABB 构造

    @staticmethod  # 静态方法
    def from_tensors(lo: torch.Tensor, hi: torch.Tensor) -> AABB:  # 由张量创建 AABB
        """Create an AABB from torch tensors.

        Args:
            lo: Value (3,) lower bound tensor.
            hi: Value (3,) upper bound tensor.

        Returns:
            AABB: A new AABB instance with min/max on lo.device.
        """
        # 中文释义：由 torch 张量创建 AABB。
        dev = lo.device  # 取下界张量设备
        lo = lo.to(dtype=torch.float32, device=dev).reshape(3)  # 下界规范化
        hi = hi.to(dtype=torch.float32, device=dev).reshape(3)  # 上界规范化
        return AABB(min=torch.minimum(lo, hi), max=torch.maximum(lo, hi), device=dev)  # 构造 AABB

    def corners(self) -> torch.Tensor:  # 计算 8 个角点
        """Return the 8 corner points.

        Returns:
            torch.Tensor: (8, 3) corners on this AABB's device.
        """
        # 中文释义：返回 8 个角点。
        lo, hi = self.min, self.max  # 解包上下界
        return torch.stack(  # 堆叠 8 个角点
            [  # 开始八个角点列表
                torch.stack([lo[0], lo[1], lo[2]]),  # 角点 0
                torch.stack([lo[0], lo[1], hi[2]]),  # 角点 1
                torch.stack([lo[0], hi[1], lo[2]]),  # 角点 2
                torch.stack([lo[0], hi[1], hi[2]]),  # 角点 3
                torch.stack([hi[0], lo[1], lo[2]]),  # 角点 4
                torch.stack([hi[0], lo[1], hi[2]]),  # 角点 5
                torch.stack([hi[0], hi[1], lo[2]]),  # 角点 6
                torch.stack([hi[0], hi[1], hi[2]]),  # 角点 7
            ],  # 结束八个角点列表
            dim=0,  # 沿第 0 维堆叠成 (8,3)
        ).to(dtype=torch.float32, device=self.device)  # 搬到自身设备

    def center(self) -> torch.Tensor:  # 计算中心点
        """Compute the center of the AABB.

        Returns:
            torch.Tensor: (3,) center point.
        """
        # 中文释义：计算 AABB 中心点。
        return 0.5 * (self.min + self.max)  # 上下界均值即中心

    def extent(self) -> torch.Tensor:  # 计算各边长度
        """Compute side lengths.

        Returns:
            torch.Tensor: (3,) lengths (max - min).
        """
        # 中文释义：计算各边长度。
        return self.max - self.min  # 上界减下界

    def transform_by_base(  # 施加刚体变换生成外接盒
        self,  # 自身
        base_pos: TensorLike,  # 基座平移 (3,)
        base_quat_wxyz: TensorLike,  # 基座姿态四元数 (4,)
    ) -> AABB:  # 返回变换后的外接 AABB
        """Create an enclosing AABB after applying a rigid transform.

        Args:
            base_pos: Value (3,) translation.
            base_quat_wxyz: Value (4,) rotation as WXYZ quaternion.

        Returns:
            AABB: Enclosing AABB after transform.
        """
        # 中文释义：施加刚体变换后创建外接 AABB。
        rotmat = quat_to_rotmat_wxyz_torch(  # 四元数转旋转矩阵
            torch.as_tensor(base_quat_wxyz, dtype=torch.float32, device=self.device),  # 四元数转张量
        )  # 结束旋转矩阵计算
        t = torch.as_tensor(base_pos, dtype=torch.float32, device=self.device).reshape(  # 平移量转 (3,) 张量
            3,  # 目标形状为 (3,)
        )  # 结束 reshape 调用
        cs = (self.corners() @ rotmat.T) + t  # 角点先旋转后平移
        return AABB(  # 构造变换后的外接盒
            min=cs.min(dim=0).values,  # 逐轴最小值
            max=cs.max(dim=0).values,  # 逐轴最大值
            device=self.device,  # 记录设备
        )  # 结束变换盒构造

    def with_margin(self, margin: float | Sequence[float]) -> AABB:  # 按边距收缩或扩张
        """Shrink (positive margin) or expand (negative margin) uniformly or per-axis.

        Args:
            margin: Scalar or (mx, my, mz) in meters.

        Returns:
            AABB: Margin-adjusted AABB (never inverted).
        """
        # 中文释义：均匀或逐轴地收缩（正边距）或扩张（负边距）包围盒。
        m = torch.as_tensor(margin, dtype=torch.float32, device=self.device)  # 边距转张量
        if m.ndim == 0:  # 标量边距
            m = m.repeat(3)  # 复制到 3 维
        lo = self.min + m  # 下界加边距
        hi = self.max - m  # 上界减边距
        cen = 0.5 * (self.min + self.max)  # 中心
        lo = torch.minimum(lo, cen)  # 防止下界越过中心（倒置）
        hi = torch.maximum(hi, cen)  # 防止上界越过中心（倒置）
        return AABB(min=lo, max=hi, device=self.device)  # 返回调整后的盒

    def contains(self, xyz: TensorLike) -> torch.Tensor:  # 判断点是否在盒内
        """Check if a point or batch of points are inside/on the boundary.

        Args:
            xyz: Value (3,) point or (B, 3) batch of points.

        Returns:
            torch.Tensor: (B,) bool mask. For a single point input (3,), this is a
            1-element tensor.
        """
        # 中文释义：判断一个点或一批点是否在盒内（含边界）。
        p = torch.as_tensor(xyz, dtype=torch.float32, device=self.device)  # 输入转张量
        p = p.view(1, 3) if p.ndim == 1 else p.view(-1, 3)  # 一维转 (1,3)，否则展平为 (-1,3)
        return ((p >= self.min) & (p <= self.max)).all(dim=1)  # 三个坐标均在界内即 True

    def clamp(self, xyz: TensorLike) -> torch.Tensor:  # 把点裁剪到盒内
        """Clamp a point or batch of points to lie inside the AABB.

        Args:
            xyz: Value (3,) or (B, 3) tensor.

        Returns:
            torch.Tensor: Same shape as input, clamped.
        """
        # 中文释义：把点或点集裁剪到 AABB 内。
        p = torch.as_tensor(xyz, dtype=torch.float32, device=self.device)  # 输入转张量
        return torch.minimum(torch.maximum(p, self.min), self.max)  # 先夹下界再夹上界

    def union(self, other: AABB) -> AABB:  # 计算两个 AABB 的并集
        """Compute the union of two AABBs.

        Args:
            other: Another AABB on the same device.

        Returns:
            AABB: Enclosing AABB.
        """
        # 中文释义：计算两个 AABB 的并集。
        return AABB(  # 构造并集盒
            min=torch.minimum(self.min, other.min),  # 逐元素取下界最小值
            max=torch.maximum(self.max, other.max),  # 逐元素取上界最大值
            device=self.device,  # 记录设备
        )  # 结束并集盒构造

    def intersection(self, other: AABB) -> AABB | None:  # 计算两个 AABB 的交集
        """Compute the intersection of two AABBs (returns None if disjoint).

        Args:
            other: Another AABB on the same device.

        Returns:
            AABB: Overlapping region, or None if there is no overlap.
        """
        # 中文释义：计算两个 AABB 的交集（不相交则返回 None）。
        lo = torch.maximum(self.min, other.min)  # 交下界取大
        hi = torch.minimum(self.max, other.max)  # 交上界取小
        if torch.any(lo > hi):  # 下界大于上界（不相交）
            return None  # 返回 None
        return AABB(min=lo, max=hi, device=self.device)  # 返回交集盒

    def half(self, axis: str = "y", side: str = "left") -> AABB:  # 沿轴切分取一半
        """Split along an axis and return one half.

        Args:
            axis: One of {"x", "y", "z"}.
            side: Value "left"/"low" or "right"/"high".

        Returns:
            AABB: The requested half.
        """
        # 中文释义：沿某轴把盒一分为二并返回其中一半。
        idx = {"x": 0, "y": 1, "z": 2}[axis]  # 轴名映射到索引
        mid = 0.5 * (self.min[idx] + self.max[idx])  # 该轴中点
        lo, hi = self.min.clone(), self.max.clone()  # 复制上下界
        if side in ("left", "low"):  # 取低半侧
            hi[idx] = mid  # 上界改中点
        else:  # 取高半侧
            lo[idx] = mid  # 下界改中点
        return AABB(min=lo, max=hi, device=self.device)  # 返回半盒
