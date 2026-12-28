"""A paintable textured quad (paper, glass pane, ...) whose texture is updated in place at runtime.

The canvas is a UV-mapped 1 x 1 x 0.001 m slab (``task/paint_quad``) scaled to ``size``; its local +Z
face is the paintable front face. Paint lives in a numpy mask (H, W) and is composited into an RGBA image that is
pushed to the rasterizer's OpenGL texture with ``glTexSubImage2D`` (depth / segmentation untouched).
With the offscreen rasterizer (``render_mode="rgb_array"``) the upload happens immediately; with the viewer
(``render_mode="human"``, the teleop collectors) it is queued and flushed on the viewer thread right before its
next frame, so recorded camera frames still see the paint. Only if neither path exists does the canvas fall back
to ``scene.draw_debug_spheres`` (real geometry, visible in depth; see :attr:`uses_debug`).

An optional stencil (:meth:`PaintCanvas.set_stencil`) draws a coloured outline of a target region into the base
image (under the paint, redrawn on every :meth:`PaintCanvas.reset`) and lets :meth:`PaintCanvas.coverage` score the
paint against the region's interior. Without a stencil the canvas behaves exactly as before.

Single-env feature: batched scenes share one texture.
"""

from __future__ import annotations  # 启用延迟注解求值（注解不在运行时立即求值）

import math  # 数学函数（ceil 等）
from collections.abc import Sequence  # 序列协议，用于类型标注

import genesis as gs  # Genesis 物理/渲染引擎
import numpy as np  # 数值数组计算
import torch  # PyTorch 张量计算

from dexsuite.utils.models_utils import get_object_path  # 按资源名解析模型文件路径
from dexsuite.utils.robot_utils import link_entities  # 将子实体挂接到父实体连杆

_LOCAL_NORMAL = np.array([0.0, 0.0, 1.0])  # 画布局部坐标下的正面法向（+Z）
# 可绘制面相对板中心沿法向的偏移（米），即 1 mm 厚板的 +Z 面
FACE_OFFSET = 0.0005  # the paintable +z face of the 1 mm slab（可绘制面沿 +Z 法向偏移 0.5 mm）


def _quat_to_mat(q: np.ndarray) -> np.ndarray:  # 将 wxyz 四元数转换为 3x3 旋转矩阵
    w, x, y, z = (float(v) for v in q)  # 解包四元数各分量并转为 float
    return np.array(  # 按标准公式构造旋转矩阵
        [  # 旋转矩阵三行列表
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],  # 矩阵第一行
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],  # 矩阵第二行
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],  # 矩阵第三行
        ]  # 三行列表结束
    )  # 返回旋转矩阵


def _gl_upload(tex, image: np.ndarray) -> None:  # 就地把图像写入 pyrender 纹理
    """Write ``image`` into the pyrender texture in place; the GL context must be current on this thread."""
    from OpenGL.GL import GL_RGBA, GL_TEXTURE_2D, GL_UNSIGNED_BYTE, glGenerateMipmap, glTexSubImage2D  # 延迟导入 OpenGL 函数与常量

    tex.source = image  # 记录纹理源图像，供后续读取或重传
    if tex._in_context():  # 仅当该纹理所属 GL 上下文是当前上下文时才可上传
        data = np.ascontiguousarray(np.flip(image, axis=0)).reshape(-1)  # 上下翻转以匹配 GL 纹理坐标并展平为一维
        tex._bind()  # 绑定该纹理为当前 GL 纹理
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, image.shape[1], image.shape[0], GL_RGBA, GL_UNSIGNED_BYTE, data)  # 用整幅 RGBA 数据局部更新纹理
        glGenerateMipmap(GL_TEXTURE_2D)  # 重新生成多级渐远纹理
        tex._unbind()  # 解绑纹理


def _to_np(t) -> np.ndarray:  # 将张量或任意输入统一转为 float64 numpy 数组
    return t.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(t) else np.asarray(t, dtype=np.float64)  # 张量先脱离计算图转 CPU，否则直接转数组


def _shift(mask: np.ndarray, dr: int, dc: int) -> np.ndarray:  # 将掩码按 (行, 列) 平移并用零填充
    """``mask`` moved by (dr, dc) texels, zero-filled."""
    H, W = mask.shape  # 读取掩码尺寸
    out = np.zeros_like(mask)  # 分配同形状全零输出
    r0, r1 = max(dr, 0), min(H + dr, H)  # 计算目标行范围并裁剪到边界
    c0, c1 = max(dc, 0), min(W + dc, W)  # 计算目标列范围并裁剪到边界
    out[r0:r1, c0:c1] = mask[r0 - dr : r1 - dr, c0 - dc : c1 - dc]  # 把源区域搬到目标区域，越界部分保持零
    return out  # 返回平移后的掩码


def _disc_offsets(radius: int) -> list[tuple[int, int]]:  # 返回半径 radius 圆盘内（不含圆心）的像素偏移列表
    r = int(radius)  # 半径取整
    return [(dr, dc) for dr in range(-r, r + 1) for dc in range(-r, r + 1) if 0 < dr * dr + dc * dc <= r * r]  # 枚举所有落在圆盘内的偏移


def stencil_outline(interior: np.ndarray, width_px: int) -> np.ndarray:  # 生成跨内部区域边界的环形轮廓掩码
    """Boolean ring about ``width_px`` texels wide straddling the boundary of ``interior`` (H, W bool)."""
    interior = np.asarray(interior, dtype=bool)  # 确保内部掩码为布尔数组
    r_out = max(int(math.ceil(0.5 * int(width_px))), 1)  # 向外膨胀半径（至少 1 像素）
    r_in = max(int(width_px) - r_out, 0)  # 向内腐蚀半径（不小于 0）
    dilated, eroded = interior.copy(), interior.copy()  # 初始化膨胀与腐蚀结果
    for dr, dc in _disc_offsets(r_out):  # 遍历外半径内的所有偏移
        dilated |= _shift(interior, dr, dc)  # 逐偏移求并集实现膨胀
    for dr, dc in _disc_offsets(r_in):  # 遍历内半径内的所有偏移
        eroded &= _shift(interior, dr, dc)  # 逐偏移求交集实现腐蚀
    return dilated & ~eroded  # 膨胀减腐蚀得到跨边界的环


def region_coverage(mask: np.ndarray, interior: np.ndarray | None, threshold: float, region: str | None) -> float:  # 计算绘制掩码相对模板区域的覆盖统计
    """Paint statistics of ``mask`` (H, W float in [0, 1]) against a stencil ``interior`` (H, W bool or None).

    ``region=None``: fraction of all texels above ``threshold``. ``"inside"``: fraction of the interior texels above
    ``threshold``. ``"outside"``: share of the paint mass (sum of the mask) lying outside the interior, 0 when
    nothing is painted.
    """
    if region is None:  # 未指定区域：统计整幅图
        return float((mask > threshold).mean())  # 返回超过阈值的像素占比
    if interior is None:  # 指定了区域但缺少模板
        raise ValueError("coverage(region=...) needs a stencil; call set_stencil() first")  # 报错提示先设置模板
    if region == "inside":  # 只统计内部区域
        return float((mask[interior] > threshold).mean()) if interior.any() else 0.0  # 内部超阈值像素占比，内部为空则 0
    if region == "outside":  # 统计外部绘制占全部绘制的比例
        total = float(mask.sum())  # 全部绘制总量
        return float(mask[~interior].sum() / total) if total > 0.0 else 0.0  # 外部绘制占比，无绘制则 0
    raise ValueError(f"unknown coverage region {region!r} (None, 'inside' or 'outside')")  # 未知区域名时报错


class PaintCanvas:  # 可绘制纹理四边形（纸面、玻璃板等）
    """Paintable quad. Build in ``_setup_scene``; call :meth:`reset` in ``_on_episode_start``."""

    def __init__(  # 构造画布对象
        self,  # 实例自身
        scene,  # Genesis 场景对象
        *,  # 其后参数只能按关键字传入
        size: Sequence[float],  # 画布物理尺寸（宽, 高），单位米
        res: Sequence[int] = (512, 512),  # 纹理分辨率（高, 宽），单位像素
        base_rgb: Sequence[int] = (245, 245, 245),  # 底色 RGB（0~255）
        paint_rgb: Sequence[int] = (25, 25, 25),  # 笔迹色 RGB（0~255）
        pos: Sequence[float] = (0.0, 0.0, 0.0),  # 世界坐标位置（米）
        quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),  # 世界坐标朝向（wxyz 四元数，默认无旋转）
        attach_to=None,  # 若给定，可将画布挂接到该父实体
        parent_link_name: str = "",  # 挂接所用的父连杆名
        max_debug_points: int = 4000,  # 调试球模式最多绘制的点数
    ) -> None:  # 无返回值
        self.scene = scene  # 保存场景引用
        self.size = (float(size[0]), float(size[1]))  # 保存画布宽高（米）
        self.height, self.width = int(res[0]), int(res[1])  # 保存纹理高宽（像素）
        self._base = np.asarray(base_rgb, dtype=np.float32)  # 底色数组（float32，0~255）
        self._paint = np.asarray(paint_rgb, dtype=np.float32)  # 笔迹色数组（float32，0~255）
        # 含轮廓描边的底图（H,W,3）；None 表示尚未设置模板
        self._base_image: np.ndarray | None = None  # (H, W, 3) base with the stencil outline drawn in（含轮廓描边的底图）
        self._stencil: np.ndarray | None = None  # 模板内部掩码（H,W 布尔）
        self._outline: np.ndarray | None = None  # 轮廓环掩码（H,W 布尔）
        self.mask = np.zeros((self.height, self.width), dtype=np.float32)  # 绘制蒙版，取值范围 [0,1]
        self.image = np.empty((self.height, self.width, 4), dtype=np.uint8)  # 待上传的 RGBA 图像缓冲
        self.image[..., 3] = 255  # 将 alpha 通道全部设为不透明
        self._compose()  # 依据蒙版合成初始图像
        self._attached = attach_to is not None  # 是否需要挂接到父实体
        self._use_debug = False  # 是否已回退到调试球绘制
        self._debug_node = None  # 当前调试球对象句柄
        self._debug_points: list[np.ndarray] = []  # 调试模式下累计的世界坐标点
        self._max_debug_points = int(max_debug_points)  # 调试点数量上限
        self._warned = False  # 是否已输出过纹理更新失败告警
        self._rng = np.random.default_rng(0)  # 固定种子的随机数发生器

        self.entity = scene.add_entity(  # 向场景添加画布实体
            gs.morphs.Mesh(  # 使用网格几何体
                file=str(get_object_path("task/paint_quad")),  # 单位四边形模型文件路径
                scale=(self.size[0], self.size[1], 1.0),  # 按宽高缩放，厚度保持 1
                pos=tuple(float(v) for v in pos),  # 位置（米）
                quat=tuple(float(v) for v in quat),  # 朝向（wxyz 四元数）
                fixed=True,  # 固定不动，不参与动力学
                collision=False,  # 不参与碰撞检测
                visualization=True,  # 参与可视化渲染
                batch_fixed_verts=self._attached,  # 挂接时按批次固定顶点
            ),  # 几何体参数结束
            material=gs.materials.Rigid(rho=50.0),  # 刚体材质，密度 50 kg/m^3
            surface=gs.surfaces.Default(  # 默认表面材质
                diffuse_texture=gs.textures.ImageTexture(image_array=self.image.copy()),  # 以当前图像作为漫反射纹理
                double_sided=True,  # 双面可见
            ),  # 表面参数结束
        )  # 实体创建完成
        if self._attached:  # 需要挂接时
            link_entities(  # 将画布挂接到父实体的指定连杆
                parent_entity=attach_to,  # 父实体
                child_entity=self.entity,  # 子实体（画布）
                parent_link_name=parent_link_name,  # 父连杆名
                child_link_name=self.entity.links[0].name,  # 子连杆名取画布第一个连杆
            )  # 挂接完成

    # ------------------------------------------------------------------ pose
    def pose(self) -> tuple[np.ndarray, np.ndarray]:  # 返回画布中心的世界位姿
        """World (pos (3,), rotation matrix (3, 3)) of the canvas centre (env 0 when batched)."""
        pos = _to_np(self.entity.get_pos())  # 读取位置（批量时可能为二维）
        quat = _to_np(self.entity.get_quat())  # 读取四元数
        if pos.ndim == 2:  # 批量化时只取第 0 个环境
            pos, quat = pos[0], quat[0]  # 取首个环境的位姿
        return pos, _quat_to_mat(quat)  # 返回位置与旋转矩阵

    def normal(self) -> np.ndarray:  # 返回画布正面法向（世界坐标）
        _, rot = self.pose()  # 只取旋转矩阵
        return rot @ _LOCAL_NORMAL  # 把局部 +Z 法向旋转到世界系

    # ------------------------------------------------------------------ hits
    def spray_hits(  # 在锥形随机射线束内求与画布正面的交点
        self,  # 实例自身
        origin,  # 射线起点（世界坐标）
        direction,  # 射线束中心方向
        *,  # 其后参数只能按关键字传入
        half_angle_rad: float,  # 射线束半锥角（弧度）
        n_rays: int = 32,  # 采样射线数
        near: float = 0.02,  # 最近有效命中距离（米）
        far: float = 0.5,  # 最远有效命中距离（米）
        rng: np.random.Generator | None = None,  # 可选随机数发生器
    ) -> tuple[np.ndarray, np.ndarray]:  # 返回命中点 UV 与世界坐标
        """Intersect a random cone of rays with the front face.

        Returns ``(uv (M, 2) in [0, 1]^2, points_world (M, 3))`` for the rays that hit within
        ``[near, far]`` while travelling against the face normal.
        """
        rng = rng or self._rng  # 未传入时使用内部随机数发生器
        o = _to_np(origin).reshape(3)  # 起点转为一维 3 元素数组
        d = _to_np(direction).reshape(3)  # 中心方向转为一维 3 元素数组
        d = d / max(np.linalg.norm(d), 1e-9)  # 归一化方向，避免除零
        helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])  # 选一个与方向不共线的辅助向量
        e1 = np.cross(d, helper)  # 构造与方向垂直的第一基向量
        e1 /= max(np.linalg.norm(e1), 1e-9)  # 归一化 e1
        e2 = np.cross(d, e1)  # 构造同时垂直于方向和 e1 的第二基向量
        theta = float(half_angle_rad) * np.sqrt(rng.random(n_rays))  # 极角：开方采样使圆盘内均匀分布
        phi = 2.0 * math.pi * rng.random(n_rays)  # 方位角
        dirs = (  # 合成每条射线的方向
            np.cos(theta)[:, None] * d  # 沿中心方向的分量
            + np.sin(theta)[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)  # 垂直于方向的切向分量
        )  # 方向合成结束
        pos, rot = self.pose()  # 取画布位姿
        n = rot @ _LOCAL_NORMAL  # 世界坐标正面法向
        pos = pos + FACE_OFFSET * n  # 把参考点移到可绘制表面
        denom = dirs @ n  # 射线方向与法向的点积
        valid = denom < -1e-6  # 仅保留逆着法向前进的射线
        s_hit = ((pos - o) @ n) / np.where(valid, denom, -1.0)  # 参数化求射线与平面的交点距离
        valid &= (s_hit >= near) & (s_hit <= far)  # 距离需落在 [near, far] 内
        pts = o + s_hit[:, None] * dirs  # 计算命中点的世界坐标
        # 对世界坐标差逐行应用 rot^T，转到画布局部坐标
        local = (pts - pos) @ rot  # rot^T applied row-wise（逐行右乘 rot 等价于左乘其转置）
        uv = np.stack([local[:, 0] / self.size[0] + 0.5, local[:, 1] / self.size[1] + 0.5], axis=1)  # 局部 xy 平移到 [0,1] 的 UV
        valid &= (uv >= 0.0).all(axis=1) & (uv <= 1.0).all(axis=1)  # 只保留 UV 落在画布内的射线
        return uv[valid], pts[valid]  # 返回有效 UV 与对应命中点

    # ------------------------------------------------------------------ paint
    def splat(self, uv, radius_m: float, strength: float = 0.6) -> int:  # 在给定 UV 处叠加高斯笔迹
        """Add Gaussian blobs (sigma = radius / 2) at the given UVs; returns the number of blobs."""
        uv = _to_np(uv).reshape(-1, 2)  # 把 UV 规范为 (N,2)
        if uv.shape[0] == 0:  # 没有输入点
            return 0  # 直接返回 0
        H, W = self.height, self.width  # 纹理尺寸
        sigma = max(0.5 * float(radius_m) * self.px_per_m, 0.75)  # 高斯标准差（像素），半径的一半且至少 0.75
        win = int(math.ceil(2.5 * sigma))  # 高斯核窗口半径（像素）
        ys = np.arange(-win, win + 1, dtype=np.float32)  # 窗口内的坐标序列
        gy, gx = np.meshgrid(ys, ys, indexing="ij")  # 生成二维网格坐标
        kernel = (np.exp(-(gx**2 + gy**2) / (2.0 * sigma**2)) * float(strength)).astype(np.float32)  # 高斯核乘以强度
        cols = np.rint(uv[:, 0] * W).astype(int)  # 由 u 换算列索引
        # OBJ 的 v 轴朝上，需翻转后换算为图像行索引
        rows = np.rint((1.0 - uv[:, 1]) * H).astype(int)  # OBJ v = 0 is the bottom image row（翻转 v 轴换算图像行）
        for r, c in zip(rows.tolist(), cols.tolist()):  # 逐点叠加高斯斑
            r0, r1 = max(r - win, 0), min(r + win + 1, H)  # 窗口行范围裁剪到图像内
            c0, c1 = max(c - win, 0), min(c + win + 1, W)  # 窗口列范围裁剪到图像内
            if r0 >= r1 or c0 >= c1:  # 窗口完全越界
                continue  # 跳过该点
            k = kernel[r0 - (r - win) : r1 - (r - win), c0 - (c - win) : c1 - (c - win)]  # 取出窗口对应的核片段
            np.minimum(self.mask[r0:r1, c0:c1] + k, 1.0, out=self.mask[r0:r1, c0:c1])  # 叠加并截断到 1
        return int(uv.shape[0])  # 返回处理的点数

    def coverage(self, threshold: float = 0.5, region: str | None = None) -> float:  # 返回蒙版的覆盖比例
        """Fraction of texels whose paint mask exceeds ``threshold``; see :func:`region_coverage` for ``region``."""
        return region_coverage(self.mask, self._stencil, threshold, region)  # 委托给区域统计函数

    @property  # 属性装饰器
    def px_per_m(self) -> float:  # 每米对应的像素数（横纵平均）
        return 0.5 * (self.width / self.size[0] + self.height / self.size[1])  # 横纵分辨率取平均

    # ------------------------------------------------------------------ stencil
    def set_stencil(  # 设置模板并绘制轮廓
        self,  # 实例自身
        interior: np.ndarray,  # 模板内部掩码（H,W 布尔）
        *,  # 其后参数只能按关键字传入
        outline_rgb: Sequence[int] = (220, 30, 30),  # 轮廓颜色 RGB（0~255）
        outline_m: float = 0.004,  # 轮廓宽度（米）
        outline_px: int | None = None,  # 轮廓宽度（像素），优先于 outline_m
    ) -> None:  # 无返回值
        """Score paint against ``interior`` (H, W bool) and draw its outline into the base image.

        The outline is a ring ``outline_px`` texels wide (default: ``outline_m`` converted with the canvas resolution)
        centred on the interior boundary; it sits under the paint and is redrawn by :meth:`reset`.
        """
        interior = np.asarray(interior, dtype=bool)  # 确保内部掩码为布尔数组
        if interior.shape != (self.height, self.width):  # 校验尺寸与画布一致
            raise ValueError(f"stencil shape {interior.shape} != canvas ({self.height}, {self.width})")  # 尺寸不符则报错
        if outline_px is None:  # 未指定像素宽度时
            outline_px = max(int(round(float(outline_m) * self.px_per_m)), 1)  # 由米制宽度换算像素，至少 1
        outline = stencil_outline(interior, int(outline_px))  # 计算轮廓环
        base = np.broadcast_to(self._base, (self.height, self.width, 3)).copy()  # 构造 (H,W,3) 底色图
        base[outline] = np.asarray(outline_rgb, dtype=np.float32)  # 轮廓像素涂成轮廓色
        self._stencil, self._outline, self._base_image = interior, outline, base  # 保存模板、轮廓与底图
        if self.entity.is_built:  # 实体已构建时才可上传
            self.upload()  # 立即刷新纹理

    def clear_stencil(self) -> None:  # 清除模板与轮廓
        self._stencil = self._outline = self._base_image = None  # 三个状态一并置空
        if self.entity.is_built:  # 实体已构建时
            self.upload()  # 刷新纹理

    @property  # 属性装饰器
    def stencil(self) -> np.ndarray | None:  # 当前模板内部掩码
        """Interior mask (H, W bool) of the current stencil, or None."""
        return self._stencil  # 返回内部掩码

    @property  # 属性装饰器
    def outline(self) -> np.ndarray | None:  # 当前轮廓环掩码
        """Outline ring (H, W bool) drawn into the base image, or None."""
        return self._outline  # 返回轮廓掩码

    def reset(self) -> None:  # 重置画布（清空笔迹）
        self.mask.fill(0.0)  # 蒙版清零
        self._debug_points.clear()  # 清空调试点缓存
        if self._debug_node is not None:  # 存在旧调试对象时先删除
            try:  # 尽力删除，忽略异常
                self.scene.clear_debug_object(self._debug_node)  # 删除调试球对象
            except Exception:  # noqa: BLE001 - best effort（删除调试对象失败可忽略）
                pass  # 删除失败也继续
            self._debug_node = None  # 清空调试对象句柄
        if self.entity.is_built:  # 实体已构建时
            self.upload()  # 刷新纹理

    @property  # 属性装饰器
    def uses_debug(self) -> bool:  # 是否已回退到调试球模式
        """True once the canvas has fallen back to debug spheres (viewer mode or no offscreen rasterizer)."""
        return self._use_debug  # 返回回退标志

    # ------------------------------------------------------------------ upload
    def _compose(self) -> None:  # 把蒙版合成进 RGBA 图像
        m = self.mask[..., None]  # 增加通道维度便于广播 (H,W,1)
        base = self._base if self._base_image is None else self._base_image  # 选择底图（有轮廓图时优先）
        rgb = base * (1.0 - m) + self._paint * m  # 按蒙版线性混合底色与笔迹色
        self.image[..., :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)  # 四舍五入并写入 RGB 通道

    def upload(self, new_points_world=None) -> None:  # 把当前蒙版推送到 GPU 纹理或调试球
        """Push the current mask to the GPU texture (or to debug spheres on the fallback path)."""
        if new_points_world is not None and self._use_debug:  # 调试模式下累计新点
            self._debug_points.append(np.asarray(new_points_world, dtype=np.float32).reshape(-1, 3))  # 规范为 (N,3) 并缓存
        if self._use_debug:  # 已回退到调试模式
            self._redraw_debug()  # 重绘调试球
            return  # 结束
        self._compose()  # 合成最新图像
        try:  # 尝试纹理上传
            self._upload_texture()  # 执行上传
        except Exception as exc:  # noqa: BLE001 - private renderer API（渲染器私有 API 调用失败）
            if not self._warned:  # 仅首次失败时告警
                gs.logger.warning(f"PaintCanvas: texture update failed ({exc!r}).")  # 输出告警
                self._warned = True  # 标记已告警
            # 非结构性异常视为瞬时 GL 错误，保留蒙版待下次重试
            if not isinstance(exc, (RuntimeError, KeyError, AttributeError)):  # 判断是否为非结构性（瞬时）异常
                return  # transient GL error: keep the mask, retry on the next upload（保留蒙版，下次上传重试）
            # 结构性异常说明无离屏光栅器/无节点，永久回退到调试球
            self._use_debug = True  # no offscreen rasterizer / no node: fall back for good（永久回退到调试球）
            if new_points_world is not None:  # 回退时补充当前点
                self._debug_points.append(np.asarray(new_points_world, dtype=np.float32).reshape(-1, 3))  # 规范并缓存
            self._redraw_debug()  # 用调试球呈现笔迹

    def _upload_texture(self) -> None:  # 实际执行纹理上传（离屏光栅器或查看器线程）
        vis = self.scene.visualizer  # 取场景可视化器
        node = vis.context.rigid_nodes[self.entity.vgeoms[0].uid]  # 按可见几何 uid 取渲染节点
        tex = node.mesh.primitives[0].material.baseColorTexture  # 取第一个图元的基色纹理
        if tex is None:  # 纹理缺失
            raise RuntimeError("canvas material has no base color texture")  # 报错
        image = self.image.copy()  # 复制待上传图像快照
        renderer = vis.rasterizer._renderer  # 取离屏光栅器
        # 离屏光栅器模式（render_mode="rgb_array"）：由本线程接管 GL 上下文
        if renderer is not None:  # offscreen rasterizer (render_mode="rgb_array"): the GL context is ours to take（有离屏光栅器）
            renderer.make_current()  # 切换为该渲染器的 GL 上下文
            try:  # 确保随后能恢复
                _gl_upload(tex, image)  # 上传纹理
            finally:  # 无论成败都恢复
                renderer.make_uncurrent()  # 解除当前 GL 上下文
            return  # 完成后结束
        viewer = getattr(vis.viewer, "_pyrender_viewer", None)  # 取 pyrender 查看器
        if viewer is None or not viewer.is_active:  # 无可用查看器
            raise RuntimeError("no offscreen rasterizer and no live viewer")  # 报错
        if not viewer.run_in_thread:  # 查看器不在独立线程运行
            viewer.switch_to()  # 切到查看器 GL 上下文
            _gl_upload(tex, image)  # 同步上传
            return  # 结束
        # Threaded viewer: GL calls must run on the viewer thread. Queue the upload and flush it right before the
        # viewer renders its next frame (on-screen or camera), where the context is current and render_lock is held.
        pending = getattr(viewer, "_gs_paint_uploads", None)  # 取挂起的上传队列
        if pending is None:  # 首次创建队列
            original_render = viewer._render  # 保存原始渲染函数
            pending = {}  # 新建空队列

            def _render_with_paint(*args, **kwargs):  # 包装渲染函数，在渲染前冲刷上传队列
                # popitem is atomic, so an env-thread insert during the drain is never lost; a failing upload must
                # not escape (it would kill the viewer loop and leave render_offscreen waiting forever)
                while pending:  # 队列非空时持续冲刷
                    _, (texture, img) = pending.popitem()  # 原子地取出一个待上传项
                    try:  # 逐项上传
                        _gl_upload(texture, img)  # 上传纹理
                    except Exception as exc:  # noqa: BLE001（记录查看器线程上传错误）
                        viewer._gs_paint_error = exc  # 记录错误而不抛出，避免打断查看器循环
                return original_render(*args, **kwargs)  # 调用原始渲染

            viewer._gs_paint_uploads = pending  # 把队列挂到查看器
            viewer._render = _render_with_paint  # 替换渲染函数
        error = getattr(viewer, "_gs_paint_error", None)  # 检查是否有历史上传错误
        if error is not None:  # 有错误则抛出
            raise RuntimeError(f"viewer-thread texture upload failed: {error!r}")  # 报告查看器线程上传失败
        pending[id(tex)] = (tex, image)  # 以纹理 id 为键入队

    def _redraw_debug(self) -> None:  # 用调试球重绘当前笔迹
        if self._debug_node is not None:  # 存在旧调试对象
            try:  # 尽力删除
                self.scene.clear_debug_object(self._debug_node)  # 删除调试球
            except Exception:  # noqa: BLE001（删除调试球失败可忽略）
                pass  # 删除失败也继续
            self._debug_node = None  # 清空句柄
        if not self._debug_points:  # 无点可画
            return  # 结束
        pts = np.concatenate(self._debug_points, axis=0)  # 合并所有点为 (N,3)
        if pts.shape[0] > self._max_debug_points:  # 点数超过上限
            pts = pts[np.linspace(0, pts.shape[0] - 1, self._max_debug_points).astype(int)]  # 均匀下采样
            self._debug_points = [pts]  # 用下采样结果替换缓存
        color = (*(self._paint / 255.0).tolist(), 1.0)  # 笔迹 RGB 归一化并附加 alpha
        radius = 0.35 * self.size[0] / self.width * 8.0  # 调试球半径（米）
        self._debug_node = self.scene.draw_debug_spheres(pts, radius=radius, color=color)  # 绘制并记录句柄
