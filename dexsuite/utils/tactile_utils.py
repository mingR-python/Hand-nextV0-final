# 机器人层触觉辅助工具模块。
"""Robot-level tactile helpers."""

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

from dataclasses import dataclass  # 导入数据类装饰器，用于定义轻量规格结构
from itertools import product  # 导入笛卡尔积工具，用于生成 SDF 三线性插值邻域

import genesis.utils.geom as gu  # Genesis 几何变换工具，提供坐标与位姿变换
import numpy as np  # 数值计算库，用于网格顶点与采样点处理
import torch  # PyTorch 张量计算
import trimesh  # 三角网格处理库，用于射线求交与网格包围盒

from dexsuite.utils.orientation_utils import quat_to_rotmat_wxyz_torch  # 四元数（wxyz 顺序）转旋转矩阵


@dataclass(frozen=True)  # 不可变数据类，构建后字段不可修改
class _PadSpec:  # 单个触觉垫的静态规格
    name: str  # 触觉垫名称（触觉连杆名）
    link: object  # 触觉连杆的 Genesis 对象
    link_idx_local: int  # 连杆在实体内部的局部索引
    points_local: torch.Tensor  # 采样点位置，形状 (N, 3)，位于连杆局部系，单位米
    center_local: torch.Tensor  # 采样点中心，形状 (3,)，位于连杆局部系，单位米
    radius: float  # 采样点集相对中心的包围半径，单位米
    normal_axis_local: torch.Tensor  # 触觉垫法向轴，形状 (3,)，位于连杆局部系
    rows: int  # 触觉网格行数
    cols: int  # 触觉网格列数


@dataclass(frozen=True)  # 不可变数据类，构建后字段不可修改
class _ExternalGeomSpec:  # 外部几何体（非本实体）的近似球体规格
    geom_idx: int  # 几何体在求解器中的全局索引
    link: object  # 几何体所属的 Genesis 连杆对象
    center_local: torch.Tensor  # 几何体中心，形状 (3,)，位于连杆局部系，单位米
    radius: float  # 几何体包围半径，单位米


@dataclass(frozen=True)  # 不可变数据类，构建后字段不可修改
class _GeomSDFCache:  # 单个几何体的 SDF 查询缓存
    T_mesh_to_sdf: torch.Tensor  # 网格坐标系到 SDF 坐标系的齐次变换，形状 (4, 4)
    sdf_res: torch.Tensor  # SDF 网格分辨率（各轴体素数），形状 (3,)
    sdf_val: torch.Tensor  # SDF 数值体素网格，形状 (nx, ny, nz)，单位米
    sdf_grad: torch.Tensor  # SDF 梯度体素网格，形状 (nx, ny, nz, 3)
    sdf_max: float  # 截断 SDF 的最大距离，单位米
    sdf_cell_size: float  # 单个 SDF 体素的边长，单位米
    init_pos: torch.Tensor  # 几何体初始位置，形状 (3,)，单位米
    init_quat: torch.Tensor  # 几何体初始姿态四元数（wxyz），形状 (4,)


@dataclass(frozen=True)  # 不可变数据类，构建后字段不可修改
class _PadKinematics:  # 触觉垫某一步的运动学状态
    pos: torch.Tensor  # 触觉垫连杆世界位置，形状 (3,)，单位米
    quat: torch.Tensor  # 触觉垫连杆世界姿态四元数（wxyz），形状 (4,)
    linvel: torch.Tensor  # 连杆世界线速度，形状 (3,)，单位米/秒
    angvel: torch.Tensor  # 连杆世界角速度，形状 (3,)，单位弧度/秒
    net_force: torch.Tensor  # 连杆受到的净接触力，形状 (3,)，单位牛顿


@dataclass  # 可变数据类，读取过程中逐点更新最近表面信息
class _ClosestSurfaceState:  # 每个触觉点到最近表面的状态记录
    signed_distance: torch.Tensor  # 最近表面的有符号距离，形状 (N,)，单位米
    normal_world: torch.Tensor  # 最近表面法向，形状 (N, 3)，位于世界系
    indenter_linvel: torch.Tensor  # 侵入体（接触几何体）世界线速度，形状 (N, 3)，单位米/秒
    indenter_angvel: torch.Tensor  # 侵入体世界角速度，形状 (N, 3)，单位弧度/秒
    closest_link_local: torch.Tensor  # 最近表面点，形状 (N, 3)，位于侵入体连杆局部系
    indenter_quat: torch.Tensor  # 侵入体连杆世界姿态四元数（wxyz），形状 (N, 4)


class RigidPadTactile:  # 刚体指尖触觉垫观测读取器
    """Read EasySim-style tactile observations for rigid fingertip pads.

    Pad samples are returned in the pad-local grid convention with Genesis contact forces mapped onto configured tactile links. Internal caches are keyed by geometry and reused across reads.
    """

    _TACTILE_KN = 1.0  # 法向触觉刚度系数，单位牛顿/米
    _TACTILE_KT = 0.1  # 切向触觉刚度系数，单位牛顿/(米/秒)
    _TACTILE_MU = 2.0  # 触觉摩擦系数，无量纲
    _NORMALIZE_SWITCH = 2e-4  # 归一化切换阈值，单位牛顿
    _NORMALIZE_FALLBACK = 8e-4  # 低力时的固定归一化除数，单位牛顿
    _SOFT_CONTACT_MARGIN = 1.5e-3  # 软接触判定裕量，单位米
    _PROXIMITY_MARGIN = 5e-3  # 外部几何体邻近筛选裕量，单位米

    def __init__(  # 构造函数
        self,  # 实例自身
        entity,  # 拥有触觉连杆的 Genesis 刚体实体
        *,  # 以下参数只能按关键字传入
        link_names: tuple[str, ...],  # 作为触觉垫的连杆名元组
        grid_size: tuple[int, int, int] | None = None,  # 触觉网格尺寸 (行, 深度, 列)，None 时用默认值
        point_distance: float = 0.002,  # 相邻触觉点间距，单位米
    ) -> None:  # 构造函数无返回值
        """Initialize the object.

        Args:
        entity: Genesis rigid entity that owns tactile links.
        link_names: Link names treated as tactile pads.
        grid_size: Tactile grid definition `(rows, depth, cols)`. Defaults to None.
        point_distance: Distance in meters between adjacent tactile points. Defaults to None.
        """
        self.entity = entity  # 保存所属刚体实体
        self.link_names = tuple(link_names)  # 保存触觉连杆名元组
        self.grid_size = tuple(int(v) for v in grid_size) if grid_size else (12, 1, 32)  # 记录网格尺寸，未指定时用 (12, 1, 32)
        self.point_distance = float(point_distance)  # 记录触觉点间距（米）
        self._single_env = bool(getattr(self.entity._solver, "n_envs", 0) == 0)  # 判断是否为单环境模式
        self._device = self.entity.get_pos().device  # 记录张量所在计算设备
        self._solver = self.entity._solver  # 保存底层物理求解器引用
        self._own_geom_start = int(self.entity.geom_start)  # 本实体几何体起始索引
        self._own_geom_end = int(self.entity.geom_end)  # 本实体几何体结束索引
        self._geom_cache: dict[int, _GeomSDFCache] = {}  # 按几何体索引缓存 SDF 数据

        self._pads = tuple(self._build_pad(name) for name in self.link_names)  # 为每个触觉连杆构建触觉垫规格
        self._external_geoms = tuple(  # 收集所有属于外部实体的几何体规格
            self._build_external_geom(geom_idx)  # 构建单个外部几何体规格
            for geom_idx in range(len(self._solver.geoms))  # 遍历求解器中的全部几何体索引
            if geom_idx < self._own_geom_start or geom_idx >= self._own_geom_end  # 只保留本实体几何体范围之外的几何体
        )  # 外部几何体集合构建完成

    def _build_pad(self, name: str) -> _PadSpec:  # 根据连杆名构建单个触觉垫规格
        link = self.entity.get_link(name)  # 按名称取得触觉连杆对象
        if len(link.geoms) == 0:  # 若连杆没有碰撞几何体
            raise ValueError(f"Tactile link '{name}' has no collision geoms.")  # 抛出异常，无法生成触觉点
        geom = link.geoms[0]  # 取第一个碰撞几何体作为触觉垫形状

        verts_local = gu.transform_by_trans_quat(  # 将几何体初始顶点变换到连杆局部系
            np.asarray(geom.init_verts, dtype=np.float32),  # 几何体初始顶点转 float32 数组
            np.asarray(geom.init_pos, dtype=np.float32),  # 几何体初始位置转 float32 数组
            np.asarray(geom.init_quat, dtype=np.float32),  # 几何体初始姿态四元数转 float32 数组
        )  # 变换完成，得到连杆局部系顶点
        mesh = trimesh.Trimesh(  # 构建用于射线求交的三角网格
            vertices=np.asarray(verts_local, dtype=np.float32),  # 网格顶点坐标
            faces=np.asarray(geom.init_faces, dtype=np.int32),  # 网格三角面索引
            process=False,  # 不做网格合并或清理，保持原始拓扑
        )  # 网格构建完成

        points_local, normal_axis_local, rows, cols = self._generate_tactile_points(mesh)  # 在网格表面生成规则触觉采样点
        points_center_local = points_local.mean(axis=0).astype(np.float32)  # 计算采样点几何中心
        points_radius = float(  # 计算采样点相对中心的最大半径（米）
            np.linalg.norm(points_local - points_center_local[None, :], axis=-1).max(),  # 逐点到中心的欧氏距离取最大值
        )  # 半径计算完成
        return _PadSpec(  # 组装并返回触觉垫规格
            name=name,  # 触觉垫名称
            link=link,  # 触觉连杆对象
            link_idx_local=int(link.idx_local),  # 连杆局部索引
            points_local=torch.as_tensor(  # 采样点转为设备上的 float32 张量
                points_local,  # 采样点 NumPy 数组
                dtype=torch.float32,  # 指定 float32 数据类型
                device=self._device,  # 放到当前计算设备
            ),  # 采样点张量创建完成
            center_local=torch.as_tensor(  # 采样点中心转为设备上的 float32 张量
                points_center_local,  # 中心 NumPy 数组
                dtype=torch.float32,  # 指定 float32 数据类型
                device=self._device,  # 放到当前计算设备
            ),  # 中心张量创建完成
            radius=points_radius,  # 包围半径（米）
            normal_axis_local=torch.as_tensor(  # 法向轴转为设备上的 float32 张量
                normal_axis_local,  # 法向轴 NumPy 数组
                dtype=torch.float32,  # 指定 float32 数据类型
                device=self._device,  # 放到当前计算设备
            ),  # 法向轴张量创建完成
            rows=rows,  # 网格行数
            cols=cols,  # 网格列数
        )  # 触觉垫规格组装完成

    def _build_external_geom(self, geom_idx: int) -> _ExternalGeomSpec:  # 构建外部几何体的近似球体规格
        geom = self._solver.geoms[int(geom_idx)]  # 按全局索引取得求解器几何体
        verts_local = gu.transform_by_trans_quat(  # 将几何体初始顶点变换到其连杆局部系
            np.asarray(geom.init_verts, dtype=np.float32),  # 几何体初始顶点转 float32 数组
            np.asarray(geom.init_pos, dtype=np.float32),  # 几何体初始位置转 float32 数组
            np.asarray(geom.init_quat, dtype=np.float32),  # 几何体初始姿态四元数转 float32 数组
        )  # 顶点变换完成
        center_local = verts_local.mean(axis=0).astype(np.float32)  # 用顶点均值近似几何体中心
        radius = float(  # 计算几何体近似包围半径（米）
            np.linalg.norm(verts_local - center_local[None, :], axis=-1).max(),  # 逐顶点到中心的距离取最大值
        )  # 半径计算完成
        return _ExternalGeomSpec(  # 组装并返回外部几何体规格
            geom_idx=int(geom_idx),  # 几何体全局索引
            link=geom.link,  # 几何体所属连杆
            center_local=torch.as_tensor(  # 几何体中心转为设备上的 float32 张量
                center_local,  # 中心 NumPy 数组
                dtype=torch.float32,  # 指定 float32 数据类型
                device=self._device,  # 放到当前计算设备
            ),  # 中心张量创建完成
            radius=radius,  # 包围半径（米）
        )  # 外部几何体规格组装完成

    def _generate_tactile_points(  # 在触觉垫网格表面上生成规则采样点
        self,  # 实例自身
        mesh: trimesh.Trimesh,  # 触觉垫三角网格
    ) -> tuple[np.ndarray, np.ndarray, int, int]:  # 返回采样点、法向轴、行数和列数
        def _raise_incomplete_tactile_hits() -> None:  # 定义射线命中不完整时的异常辅助函数
            raise RuntimeError("Incomplete tactile ray hits.")  # 抛出运行时异常，提示触觉射线命中数不足

        rows = int(self.grid_size[0])  # 网格行数
        cols = int(self.grid_size[-1])  # 网格列数（取最后一维）
        num_divs = (rows, cols)  # 两个平面方向的网格划分数

        elastomer_dims = np.diff(mesh.bounds, axis=0).squeeze()  # 计算网格包围盒各轴尺寸
        slim_axis = int(elastomer_dims.argmin())  # 取最薄的轴作为触觉垫法向轴
        center = (mesh.bounds[0] + mesh.bounds[1]) / 2.0  # 计算网格包围盒中心

        grid_axes = []  # 保存三个轴的采样坐标列表
        idx = 0  # 记录当前使用的网格维度序号
        for axis_i in range(3):  # 遍历 x、y、z 三个轴
            if axis_i == slim_axis:  # 若当前轴为最薄的法向轴
                grid_axes.append([-1.0])  # 该轴仅取一个占位坐标
                continue  # 跳过该轴的规则采样
            axis_grid = np.linspace(  # 在当前平面轴上生成等间距采样坐标
                center[axis_i]  # 采样区间中心坐标
                - self.point_distance * (num_divs[idx] + 1) / 2.0,  # 区间下界，向中心两侧各扩展半格
                center[axis_i]  # 采样区间中心坐标
                + self.point_distance * (num_divs[idx] + 1) / 2.0,  # 区间上界，与下界对称
                num_divs[idx] + 2,  # 生成网格数加两个边界点
            )  # 等间距坐标生成完成
            grid_axes.append(axis_grid[1:-1])  # 去掉两端边界点，只保留内部网格坐标
            idx += 1  # 切换到下一个平面维度

        ray_origins = np.array(list(product(grid_axes[0], grid_axes[1], grid_axes[2])), dtype=np.float32)  # 对三个轴坐标做笛卡尔积，得到射线起点
        ray_directions = np.zeros_like(ray_origins)  # 初始化射线方向为零向量
        ray_directions[:, slim_axis] = 1.0  # 射线沿最薄轴正方向射出

        try:  # 优先使用 trimesh 射线求交获取表面点
            intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)  # 构建射线与三角网格求交器
            _, index_ray, locations = intersector.intersects_id(  # 执行射线求交并取得命中信息
                ray_origins,  # 射线起点数组
                ray_directions,  # 射线方向数组
                return_locations=True,  # 要求返回命中点坐标
                multiple_hits=False,  # 每个射线只取最近一次命中
            )  # 射线求交完成
            points_local = locations[index_ray.argsort()]  # 按射线索引排序，使采样点恢复网格顺序
            if points_local.shape[0] != rows * cols:  # 若命中点数量与网格点数不一致
                _raise_incomplete_tactile_hits()  # 抛出异常，避免返回残缺触觉图
        except (AttributeError, ImportError, RuntimeError, ValueError):  # 捕获射线求交不可用或失败的情况
            # The pad mesh is flat and rectangular. If trimesh ray queries are not
            # available, project onto the mesh bounds face just like the URDF mesh.
            points_local = ray_origins.copy()  # 退化为直接使用射线起点
            points_local[:, slim_axis] = mesh.bounds[0, slim_axis]  # 将点投影到包围盒最薄轴的低侧表面

        normal_axis_local = np.eye(3, dtype=np.float32)[slim_axis]  # 构造沿最薄轴的单位法向向量
        return points_local.astype(np.float32), normal_axis_local, rows, cols  # 返回采样点、法向轴与网格尺寸

    def _geom_sdf(self, geom_idx: int) -> _GeomSDFCache:  # 获取（或构建并缓存）几何体的 SDF 数据
        geom_idx = int(geom_idx)  # 统一索引类型为整数
        cached = self._geom_cache.get(geom_idx)  # 先查缓存
        if cached is not None:  # 若缓存已存在
            return cached  # 直接返回缓存结果

        geom = self._solver.geoms[geom_idx]  # 取得求解器中的几何体对象
        cache = _GeomSDFCache(  # 组装 SDF 缓存
            T_mesh_to_sdf=torch.as_tensor(  # 网格到 SDF 的变换矩阵转为张量
                geom.T_mesh_to_sdf,  # 原始齐次变换矩阵
                dtype=torch.float32,  # 指定 float32 数据类型
                device=self._device,  # 放到当前计算设备
            ),  # 变换矩阵张量创建完成
            sdf_res=torch.as_tensor(  # SDF 网格分辨率转为张量
                geom.sdf_res,  # 原始分辨率数组
                dtype=torch.float32,  # 指定 float32 数据类型
                device=self._device,  # 放到当前计算设备
            ),  # 分辨率张量创建完成
            sdf_val=torch.as_tensor(  # SDF 数值体素转为张量
                geom.sdf_val,  # 原始 SDF 数值数组
                dtype=torch.float32,  # 指定 float32 数据类型
                device=self._device,  # 放到当前计算设备
            ),  # SDF 数值张量创建完成
            sdf_grad=torch.as_tensor(  # SDF 梯度体素转为张量
                geom.sdf_grad,  # 原始 SDF 梯度数组
                dtype=torch.float32,  # 指定 float32 数据类型
                device=self._device,  # 放到当前计算设备
            ),  # SDF 梯度张量创建完成
            sdf_max=float(geom.sdf_max),  # 记录截断 SDF 最大距离（米）
            sdf_cell_size=float(geom.sdf_cell_size),  # 记录体素边长（米）
            init_pos=torch.as_tensor(geom.init_pos, dtype=torch.float32, device=self._device),  # 几何体初始位置张量
            init_quat=torch.as_tensor(geom.init_quat, dtype=torch.float32, device=self._device),  # 几何体初始姿态四元数张量
        )  # SDF 缓存组装完成
        self._geom_cache[geom_idx] = cache  # 写入缓存，供后续查询复用
        return cache  # 返回新构建的缓存

    @staticmethod  # 静态方法，不依赖实例状态
    def _quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:  # 用四元数旋转向量
        rotmat = quat_to_rotmat_wxyz_torch(quat)  # 四元数转换为旋转矩阵
        return torch.matmul(rotmat, vec.unsqueeze(-1)).squeeze(-1)  # 矩阵乘向量并去掉多余维度

    @staticmethod  # 静态方法，不依赖实例状态
    def _quat_conjugate(quat: torch.Tensor) -> torch.Tensor:  # 计算四元数共轭
        out = quat.clone()  # 克隆输入，避免原地修改
        out[..., 1:] *= -1.0  # 虚部取反，得到共轭四元数
        return out  # 返回共轭结果

    def _point_velocities(  # 计算连杆上各局部点的世界速度
        self,  # 实例自身
        link_linvel: torch.Tensor,  # 连杆世界线速度，形状 (3,)，单位米/秒
        link_angvel: torch.Tensor,  # 连杆世界角速度，形状 (3,)，单位弧度/秒
        link_quat: torch.Tensor,  # 连杆世界姿态四元数（wxyz），形状 (4,)
        points_link_local: torch.Tensor,  # 连杆局部系中的点，形状 (N, 3)，单位米
    ) -> torch.Tensor:  # 返回各点世界速度，形状 (N, 3)
        world_offsets = self._quat_apply(  # 将局部点旋转为世界系偏移向量
            link_quat.unsqueeze(0).expand(points_link_local.shape[0], -1),  # 四元数扩展到每个点
            points_link_local,  # 各点的连杆局部坐标
        )  # 世界系偏移计算完成
        return torch.linalg.cross(  # 刚体点速度 = 角速度 × 偏移 + 线速度
            link_angvel.unsqueeze(0).expand_as(world_offsets),  # 角速度扩展到每个点
            world_offsets,  # 各点相对连杆原点的世界偏移
        ) + link_linvel.unsqueeze(0).expand_as(world_offsets)  # 叠加连杆平动速度

    def _query_sdf_world(  # 在世界系中查询给定几何体的 SDF 信息
        self,  # 实例自身
        geom_idx: int,  # 目标几何体全局索引
        points_world: torch.Tensor,  # 待查询点，形状 (N, 3)，位于世界系，单位米
        *,  # 以下参数只能按关键字传入
        env_index: int,  # 多环境模式下的环境索引
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回有符号距离、网格系法向、世界系法向、网格系最近点和连杆局部最近点
        geom = self._solver.geoms[int(geom_idx)]  # 取得目标几何体对象
        cache = self._geom_sdf(int(geom_idx))  # 取得该几何体的 SDF 缓存

        geom_pos_all = geom.get_pos()  # 读取几何体当前位置（可能含所有环境）
        geom_quat_all = geom.get_quat()  # 读取几何体当前姿态四元数（可能含所有环境）
        if self._single_env:  # 单环境模式下直接使用整体张量
            geom_pos = geom_pos_all  # 几何体世界位置
            geom_quat = geom_quat_all  # 几何体世界姿态四元数
        else:  # 多环境模式下按环境索引取分量
            geom_pos = geom_pos_all[env_index]  # 当前环境的几何体位置
            geom_quat = geom_quat_all[env_index]  # 当前环境的几何体姿态

        points_mesh = gu.inv_transform_by_trans_quat(points_world, geom_pos, geom_quat)  # 将世界点变换到几何体网格坐标系
        points_sdf = gu.transform_by_T(points_mesh, cache.T_mesh_to_sdf)  # 再从网格坐标系变换到 SDF 体素坐标系

        sdf_res = cache.sdf_res  # SDF 各轴体素分辨率
        outside = ((points_sdf >= (sdf_res - 1.0)) | (points_sdf <= 0.0)).any(dim=-1)  # 标记落在 SDF 体素范围外的点

        signed_distance = torch.empty(points_sdf.shape[0], dtype=torch.float32, device=self._device)  # 预分配有符号距离输出
        grad_sdf = torch.empty(points_sdf.shape[0], 3, dtype=torch.float32, device=self._device)  # 预分配 SDF 梯度输出

        if outside.any():  # 若存在体素范围外的点
            center = (sdf_res - 1.0) * 0.5  # 计算 SDF 体素空间中心
            delta = points_sdf[outside] - center  # 计算范围外点相对中心的偏移
            signed_distance[outside] = (  # 范围外距离按到中心距离近似
                torch.linalg.norm(delta, dim=-1) / float(cache.sdf_cell_size)  # 偏移长度换算为体素单位
            ) + float(cache.sdf_max)  # 加上截断 SDF 最大距离（米）
            grad_sdf[outside] = torch.nn.functional.normalize(delta, dim=-1)  # 范围外梯度取径向单位向量

        if (~outside).any():  # 若存在体素范围外的补集，即范围内部的点
            inside_points = points_sdf[~outside]  # 取出体素范围内的点
            base = torch.floor(inside_points).to(dtype=torch.long)  # 取体素坐标下界整数索引
            max_base = (sdf_res.to(dtype=torch.long) - 2).view(1, 3)  # 三线性插值的最大合法下界索引
            base = torch.minimum(torch.maximum(base, torch.zeros_like(base)), max_base)  # 将下界索引夹紧到合法范围

            inside_sd = torch.zeros(inside_points.shape[0], dtype=torch.float32, device=self._device)  # 初始化范围内点的插值距离
            inside_grad = torch.zeros(inside_points.shape[0], 3, dtype=torch.float32, device=self._device)  # 初始化范围内点的插值梯度

            for ox, oy, oz in product((0, 1), repeat=3):  # 遍历三线性插值的 8 个相邻体素角点
                pos_cell = base + torch.tensor(  # 计算当前角点的体素整数坐标
                    [ox, oy, oz],  # 各轴角点偏移（0 或 1）
                    dtype=torch.long,  # 指定整数类型
                    device=self._device,  # 放到当前计算设备
                )  # 角点坐标计算完成
                pos_cell_f = pos_cell.to(dtype=torch.float32)  # 角点坐标转为浮点数
                w_xyz = 1.0 - torch.abs(inside_points - pos_cell_f)  # 计算各轴方向的三线性权重
                w = w_xyz[:, 0] * w_xyz[:, 1] * w_xyz[:, 2]  # 三个轴权重相乘得到角点总权重
                inside_sd += w * cache.sdf_val[  # 按权重累加角点 SDF 值
                    pos_cell[:, 0],  # 体素 x 索引
                    pos_cell[:, 1],  # 体素 y 索引
                    pos_cell[:, 2],  # 体素 z 索引
                ]  # SDF 值采样完成
                inside_grad += w.unsqueeze(-1) * cache.sdf_grad[  # 按权重累加角点 SDF 梯度
                    pos_cell[:, 0],  # 体素 x 索引
                    pos_cell[:, 1],  # 体素 y 索引
                    pos_cell[:, 2],  # 体素 z 索引
                ]  # SDF 梯度采样完成

            signed_distance[~outside] = inside_sd  # 写入范围内点的插值距离
            grad_sdf[~outside] = inside_grad  # 写入范围内点的插值梯度

        normal_mesh = torch.nn.functional.normalize(grad_sdf, dim=-1)  # 将 SDF 梯度归一化为网格系法向
        normal_world = self._quat_apply(  # 将网格系法向旋转到世界系
            geom_quat.unsqueeze(0).expand(points_world.shape[0], -1),  # 几何体姿态四元数扩展到每个点
            normal_mesh,  # 网格系法向向量
        )  # 世界系法向计算完成
        closest_mesh = points_mesh - signed_distance.unsqueeze(-1) * normal_mesh  # 沿法向移动距离，得到网格系最近表面点
        closest_link_local = gu.transform_by_trans_quat(  # 将最近表面点变换到几何体所属连杆局部系
            closest_mesh,  # 网格系最近表面点
            cache.init_pos,  # 几何体初始位置
            cache.init_quat,  # 几何体初始姿态四元数
        )  # 连杆局部系最近点计算完成

        return signed_distance, normal_mesh, normal_world, closest_mesh, closest_link_local  # 返回距离、法向与最近点结果

    def _external_contact_geom_indices(  # 从接触对中提取与触觉垫接触的外部几何体索引
        self,  # 实例自身
        contacts: dict[str, torch.Tensor],  # Genesis 返回的接触对字典
        pad_link_idx_global: int,  # 触觉垫连杆的全局索引
        *,  # 以下参数只能按关键字传入
        env_index: int,  # 多环境模式下的环境索引
    ) -> list[int]:  # 返回外部几何体索引列表
        if self._single_env:  # 单环境模式直接读取接触字段
            link_a = contacts["link_a"]  # 接触对中第一侧连杆索引
            link_b = contacts["link_b"]  # 接触对中第二侧连杆索引
            geom_a = contacts["geom_a"]  # 接触对中第一侧几何体索引
            geom_b = contacts["geom_b"]  # 接触对中第二侧几何体索引
            valid_mask = torch.ones_like(link_a, dtype=torch.bool)  # 单环境下所有接触对均有效
        else:  # 多环境模式按环境索引读取接触字段
            link_a = contacts["link_a"][env_index]  # 当前环境第一侧连杆索引
            link_b = contacts["link_b"][env_index]  # 当前环境第二侧连杆索引
            geom_a = contacts["geom_a"][env_index]  # 当前环境第一侧几何体索引
            geom_b = contacts["geom_b"][env_index]  # 当前环境第二侧几何体索引
            valid_mask = contacts["valid_mask"][env_index]  # 当前环境的有效接触掩码

        pad_is_a = valid_mask & (link_a == int(pad_link_idx_global))  # 标记触觉垫位于接触对第一侧的项
        pad_is_b = valid_mask & (link_b == int(pad_link_idx_global))  # 标记触觉垫位于接触对第二侧的项
        other_geom = torch.cat([geom_b[pad_is_a], geom_a[pad_is_b]], dim=0)  # 收集触觉垫对侧对应的几何体索引

        if other_geom.numel() == 0:  # 若没有与触觉垫相关的接触
            return []  # 返回空列表

        external = (other_geom < self._own_geom_start) | (other_geom >= self._own_geom_end)  # 筛选不属于本实体的几何体
        other_geom = other_geom[external]  # 只保留外部几何体索引
        if other_geom.numel() == 0:  # 若过滤后没有外部几何体
            return []  # 返回空列表

        return [int(v) for v in torch.unique(other_geom).tolist()]  # 去重并转为 Python 整数列表

    def _nearby_external_geom_indices(  # 按包围球距离筛选触觉垫附近的外部几何体
        self,  # 实例自身
        pad: _PadSpec,  # 触觉垫规格
        *,  # 以下参数只能按关键字传入
        env_index: int,  # 多环境模式下的环境索引
    ) -> list[int]:  # 返回邻近外部几何体索引列表
        link_pos_all = pad.link.get_pos()  # 读取触觉垫连杆位置（可能含所有环境）
        link_quat_all = pad.link.get_quat()  # 读取触觉垫连杆姿态（可能含所有环境）
        if self._single_env:  # 单环境模式直接使用整体张量
            pad_link_pos = link_pos_all  # 触觉垫连杆位置
            pad_link_quat = link_quat_all  # 触觉垫连杆姿态
        else:  # 多环境模式按环境索引取分量
            pad_link_pos = link_pos_all[env_index]  # 当前环境的触觉垫连杆位置
            pad_link_quat = link_quat_all[env_index]  # 当前环境的触觉垫连杆姿态

        pad_center_world = gu.transform_by_trans_quat(  # 将触觉垫中心从连杆局部系变换到世界系
            pad.center_local.unsqueeze(0),  # 中心点增加批次维度
            pad_link_pos,  # 触觉垫连杆世界位置
            pad_link_quat,  # 触觉垫连杆世界姿态
        ).squeeze(0)  # 去掉批次维度，得到单个世界坐标

        nearby: list[int] = []  # 保存邻近几何体索引
        max_dist_pad = pad.radius + self._PROXIMITY_MARGIN  # 触觉垫半径加上邻近筛选裕量
        for geom_spec in self._external_geoms:  # 遍历所有外部几何体规格
            geom_link_pos_all = geom_spec.link.get_pos()  # 读取外部几何体所属连杆位置
            geom_link_quat_all = geom_spec.link.get_quat()  # 读取外部几何体所属连杆姿态
            if self._single_env:  # 单环境模式直接使用整体张量
                geom_link_pos = geom_link_pos_all  # 外部连杆位置
                geom_link_quat = geom_link_quat_all  # 外部连杆姿态
            else:  # 多环境模式按环境索引取分量
                geom_link_pos = geom_link_pos_all[env_index]  # 当前环境的外部连杆位置
                geom_link_quat = geom_link_quat_all[env_index]  # 当前环境的外部连杆姿态

            geom_center_world = gu.transform_by_trans_quat(  # 将外部几何体中心变换到世界系
                geom_spec.center_local.unsqueeze(0),  # 外部几何体中心增加批次维度
                geom_link_pos,  # 外部连杆世界位置
                geom_link_quat,  # 外部连杆世界姿态
            ).squeeze(0)  # 去掉批次维度，得到单个世界坐标
            center_dist = torch.linalg.norm(geom_center_world - pad_center_world)  # 计算两中心间欧氏距离
            if float(center_dist.item()) <= (max_dist_pad + geom_spec.radius):  # 若两包围球相交或接近
                nearby.append(geom_spec.geom_idx)  # 记录该外部几何体索引

        return nearby  # 返回邻近几何体索引列表

    def _normalize_tactile_points(self, points_raw: torch.Tensor) -> torch.Tensor:  # 对触觉点法向力做归一化
        points = points_raw.clone()  # 克隆原始触觉点，避免修改输入
        normal_force = points[:, 3].clamp(min=0.0)  # 取出第 4 列法向力并截除非负值
        max_value = normal_force.max()  # 当前采样中的最大法向力
        if float(max_value.item()) < self._NORMALIZE_SWITCH:  # 若最大力低于切换阈值
            normal_force = normal_force / self._NORMALIZE_FALLBACK  # 使用固定除数做低力归一化
        else:  # 否则按最大力归一化
            normal_force = normal_force / max_value.clamp(min=1e-9)  # 除以最大力，避免除零
        points[:, 3] = normal_force  # 将归一化后的法向力写回第 4 列
        return points  # 返回归一化后的触觉点

    def _select_env_tensor(  # 根据单/多环境模式选择张量分量
        self,  # 实例自身
        value: torch.Tensor,  # 待选择张量
        env_index: int,  # 环境索引
    ) -> torch.Tensor:  # 返回选定张量
        return value if self._single_env else value[env_index]  # 单环境返回原张量，多环境按索引取分量

    def _pad_kinematics(self, pad: _PadSpec, *, env_index: int) -> _PadKinematics:  # 读取触觉垫连杆的运动学状态
        link = pad.link  # 触觉垫所属连杆
        net_force_all = self.entity.get_links_net_contact_force()  # 读取实体各连杆净接触力

        if self._single_env:  # 单环境模式直接按连杆局部索引取力
            pad_force = net_force_all[pad.link_idx_local]  # 当前连杆净接触力
        else:  # 多环境模式先按环境索引再按连杆索引取力
            pad_force = net_force_all[env_index, pad.link_idx_local]  # 当前环境当前连杆净接触力

        return _PadKinematics(  # 组装触觉垫运动学状态
            pos=self._select_env_tensor(link.get_pos(), env_index),  # 连杆世界位置（米）
            quat=self._select_env_tensor(link.get_quat(), env_index),  # 连杆世界姿态四元数
            linvel=self._select_env_tensor(link.get_vel(), env_index),  # 连杆世界线速度（米/秒）
            angvel=self._select_env_tensor(link.get_ang(), env_index),  # 连杆世界角速度（弧度/秒）
            net_force=pad_force,  # 连杆净接触力（牛顿）
        )  # 运动学状态组装完成

    def _empty_closest_surface_state(self, num_points: int) -> _ClosestSurfaceState:  # 构造空的最近表面状态
        normal_world = torch.zeros(  # 初始化世界系法向为零向量
            num_points,  # 触觉点数量
            3,  # 每个点的三维法向
            dtype=torch.float32,  # 指定 float32 数据类型
            device=self._device,  # 放到当前计算设备
        )  # 法向张量初始化完成
        return _ClosestSurfaceState(  # 组装空的最近表面状态
            signed_distance=torch.full(  # 用正无穷表示尚未找到任何表面
                (num_points,),  # 每个点一个距离值
                float("inf"),  # 初始距离为无穷大
                dtype=torch.float32,  # 指定 float32 数据类型
                device=self._device,  # 放到当前计算设备
            ),  # 距离张量初始化完成
            normal_world=normal_world,  # 世界系法向零向量
            indenter_linvel=torch.zeros_like(normal_world),  # 侵入体线速度初始化为零
            indenter_angvel=torch.zeros_like(normal_world),  # 侵入体角速度初始化为零
            closest_link_local=torch.zeros_like(normal_world),  # 最近点局部坐标初始化为零
            indenter_quat=torch.zeros(  # 侵入体姿态四元数初始化为零
                num_points,  # 触觉点数量
                4,  # 四元数四个分量
                dtype=torch.float32,  # 指定 float32 数据类型
                device=self._device,  # 放到当前计算设备
            ),  # 四元数张量初始化完成
        )  # 空状态组装完成

    def _update_closest_surface_state(  # 用单个几何体的 SDF 结果更新各点最近表面
        self,  # 实例自身
        state: _ClosestSurfaceState,  # 原地更新的最近表面状态
        *,  # 以下参数只能按关键字传入
        geom_idx: int,  # 待查询几何体索引
        points_world: torch.Tensor,  # 触觉点世界坐标，形状 (N, 3)
        env_index: int,  # 多环境模式下的环境索引
    ) -> None:  # 原地更新，无返回值
        geom = self._solver.geoms[int(geom_idx)]  # 取得目标几何体对象
        sd, _, normal_world, _, closest_link_local = self._query_sdf_world(  # 查询该几何体对触觉点的 SDF 信息
            geom_idx,  # 几何体索引
            points_world,  # 触觉点世界坐标
            env_index=env_index,  # 环境索引
        )  # SDF 查询完成，忽略网格系法向和网格系最近点
        update = sd < state.signed_distance  # 标记当前几何体比已有表面更近的点
        if not bool(update.any().item()):  # 若没有任何点需要更新
            return  # 直接返回，保持原状态

        indenter_link = geom.link  # 当前几何体所属连杆即侵入体
        indenter_linvel = self._select_env_tensor(indenter_link.get_vel(), env_index)  # 侵入体世界线速度
        indenter_angvel = self._select_env_tensor(indenter_link.get_ang(), env_index)  # 侵入体世界角速度
        indenter_quat = self._select_env_tensor(indenter_link.get_quat(), env_index)  # 侵入体世界姿态四元数

        n_update = int(update.sum().item())  # 需要更新的点数
        state.signed_distance[update] = sd[update]  # 更新最近有符号距离
        state.normal_world[update] = normal_world[update]  # 更新世界系表面法向
        state.closest_link_local[update] = closest_link_local[update]  # 更新连杆局部系最近点
        state.indenter_linvel[update] = indenter_linvel.unsqueeze(0).expand(  # 将侵入体线速度扩展到更新点
            n_update,  # 更新点数量
            -1,  # 保持三维分量维度
        )  # 线速度写入完成
        state.indenter_angvel[update] = indenter_angvel.unsqueeze(0).expand(  # 将侵入体角速度扩展到更新点
            n_update,  # 更新点数量
            -1,  # 保持三维分量维度
        )  # 角速度写入完成
        state.indenter_quat[update] = indenter_quat.unsqueeze(0).expand(n_update, -1)  # 将侵入体姿态扩展到更新点

    def _normal_force_from_contact(  # 根据接触几何计算各触觉点法向力
        self,  # 实例自身
        pad: _PadSpec,  # 触觉垫规格
        kin: _PadKinematics,  # 触觉垫运动学状态
        state: _ClosestSurfaceState,  # 各点最近表面状态
        depth: torch.Tensor,  # 各点侵入深度，形状 (N, 1)，单位米
    ) -> torch.Tensor:  # 返回各点法向力，形状 (N, 1)
        tactile_points_linvel = self._point_velocities(  # 计算各触觉点的世界线速度
            kin.linvel,  # 触觉垫连杆线速度
            kin.angvel,  # 触觉垫连杆角速度
            kin.quat,  # 触觉垫连杆姿态四元数
            pad.points_local,  # 触觉点连杆局部坐标
        )  # 触觉点速度计算完成
        indenter_offsets_world = self._quat_apply(  # 将最近点局部坐标旋转为世界偏移
            state.indenter_quat,  # 侵入体姿态四元数
            state.closest_link_local,  # 最近点侵入体连杆局部坐标
        )  # 最近点世界偏移计算完成
        closest_points_linvel = torch.linalg.cross(  # 计算最近表面点的世界线速度
            state.indenter_angvel,  # 侵入体角速度
            indenter_offsets_world,  # 最近点世界偏移
        ) + state.indenter_linvel  # 叠加侵入体平动速度

        relative_linvel = tactile_points_linvel - closest_points_linvel  # 触觉点相对最近表面的线速度
        relative_vt = relative_linvel - state.normal_world * (  # 去除法向分量，得到切向相对速度
            state.normal_world * relative_linvel  # 相对速度在法向上的投影
        ).sum(dim=-1, keepdim=True)  # 法向投影求和，形状 (N, 1)

        normal_force_norm = self._TACTILE_KN * depth  # 法向力大小 = 刚度 × 侵入深度
        normal_force_world = normal_force_norm.unsqueeze(-1) * state.normal_world  # 法向力方向沿表面法向

        relative_vt_norm = relative_vt.norm(dim=-1)  # 切向相对速度大小
        friction_static_norm = self._TACTILE_KT * relative_vt_norm  # 静摩擦形式的切向力大小
        friction_dynamic_norm = self._TACTILE_MU * normal_force_norm  # 动摩擦上限 = 摩擦系数 × 法向力
        friction_norm = torch.minimum(friction_static_norm, friction_dynamic_norm)  # 切向力取两者较小值
        friction_world = -friction_norm.unsqueeze(-1) * (  # 摩擦力方向与切向相对速度相反
            relative_vt / relative_vt_norm.clamp(min=1e-9).unsqueeze(-1)  # 切向速度单位向量，避免除零
        )  # 世界系摩擦力计算完成

        tactile_force = normal_force_world + friction_world  # 合成法向力与切向摩擦力
        tactile_force_local = self._quat_apply(  # 将合力旋转到触觉垫连杆局部系
            self._quat_conjugate(  # 使用连杆姿态共轭做逆旋转
                kin.quat.unsqueeze(0).expand(pad.points_local.shape[0], -1),  # 连杆姿态扩展到每个触觉点
            ),  # 共轭四元数计算完成
            tactile_force,  # 世界系合力
        )  # 局部系合力计算完成
        return (tactile_force_local * pad.normal_axis_local.unsqueeze(0)).sum(  # 将局部合力投影到触觉垫法向轴
            dim=-1,  # 沿三维分量求和
            keepdim=True,  # 保留最后一维，输出形状 (N, 1)
        )  # 返回各点法向力

    def _read_pad(  # 读取单个触觉垫的完整触觉观测
        self,  # 实例自身
        pad: _PadSpec,  # 触觉垫规格
        contacts: dict[str, torch.Tensor],  # 当前接触对字典
        *,  # 以下参数只能按关键字传入
        env_index: int,  # 多环境模式下的环境索引
    ) -> dict[str, torch.Tensor]:  # 返回该触觉垫的观测字典
        kin = self._pad_kinematics(pad, env_index=env_index)  # 读取触觉垫连杆运动学状态
        points_world = gu.transform_by_trans_quat(pad.points_local, kin.pos, kin.quat)  # 将触觉点从连杆局部系变换到世界系
        candidate_geoms = self._external_contact_geom_indices(  # 优先使用接触对中的外部几何体
            contacts,  # 接触对字典
            int(pad.link.idx),  # 触觉垫连杆全局索引
            env_index=env_index,  # 环境索引
        )  # 候选几何体提取完成
        if not candidate_geoms:  # 若没有接触记录可选
            candidate_geoms = self._nearby_external_geom_indices(  # 退化为按包围球距离筛选邻近几何体
                pad,  # 触觉垫规格
                env_index=env_index,  # 环境索引
            )  # 邻近几何体筛选完成

        normal_force = torch.zeros(  # 初始化各点法向力为零
            pad.points_local.shape[0],  # 触觉点数量
            1,  # 每个点一个法向力标量
            dtype=torch.float32,  # 指定 float32 数据类型
            device=self._device,  # 放到当前计算设备
        )  # 法向力张量初始化完成
        state = self._empty_closest_surface_state(pad.points_local.shape[0])  # 初始化最近表面状态为无穷距离

        for geom_idx in candidate_geoms:  # 遍历所有候选外部几何体
            self._update_closest_surface_state(  # 用每个几何体的 SDF 更新最近表面
                state,  # 待更新的状态
                geom_idx=geom_idx,  # 当前几何体索引
                points_world=points_world,  # 触觉点世界坐标
                env_index=env_index,  # 环境索引
            )  # 当前几何体更新完成

        depth = (self._SOFT_CONTACT_MARGIN - state.signed_distance).clamp(min=0.0)  # 计算软接触侵入深度，负值截断为零
        if bool((depth > 0.0).any().item()):  # 若至少一个点发生软接触
            normal_force = self._normal_force_from_contact(pad, kin, state, depth)  # 由侵入深度计算各点法向力

        points_raw = torch.cat((points_world, normal_force.clamp(min=0.0)), dim=-1)  # 拼接位置与非负法向力，形状 (N, 4)
        points_norm = self._normalize_tactile_points(points_raw)  # 对法向力列做归一化
        grid_raw = points_raw[:, 3].reshape(pad.rows, pad.cols)  # 原始法向力重塑为触觉网格
        grid_norm = points_norm[:, 3].reshape(pad.rows, pad.cols)  # 归一化法向力重塑为触觉网格

        return {  # 返回该触觉垫的观测字典
            "contact": (grid_raw.max().view(1) > 0.0).to(dtype=torch.float32),  # 网格最大力大于零表示有接触
            "force": kin.net_force,  # 连杆净接触力，形状 (3,)，单位牛顿
            "force_norm": torch.linalg.norm(kin.net_force, dim=-1, keepdim=True),  # 净接触力大小，形状 (1,)
            "pos": kin.pos,  # 触觉垫连杆世界位置，单位米
            "quat": kin.quat,  # 触觉垫连杆世界姿态四元数
            "points_raw": points_raw,  # 原始触觉点（位置 + 原始法向力），形状 (N, 4)
            "points": points_norm,  # 归一化触觉点（位置 + 归一化法向力），形状 (N, 4)
            "force_grid": grid_raw,  # 原始法向力网格，形状 (rows, cols)
            "force_grid_norm": grid_norm,  # 归一化法向力网格，形状 (rows, cols)
        }  # 观测字典组装完成

    def _stack_env_outputs(  # 将多环境结果沿环境维堆叠
        self,  # 实例自身
        per_env: list[dict[str, dict[str, torch.Tensor]]],  # 每个环境的触觉垫观测列表
    ) -> dict[str, dict[str, torch.Tensor] | torch.Tensor]:  # 返回堆叠后的观测字典
        out: dict[str, dict[str, torch.Tensor] | torch.Tensor] = {}  # 初始化输出字典
        pad_keys = self.link_names  # 触觉垫名称元组
        field_keys = per_env[0][pad_keys[0]].keys()  # 以第一个环境第一个触觉垫的字段作为字段模板

        tactile_points = []  # 收集各触觉垫归一化点云
        tactile_points_raw = []  # 收集各触觉垫原始点云
        for pad_name in pad_keys:  # 遍历每个触觉垫
            out[pad_name] = {}  # 初始化该触觉垫的输出子字典
            for field in field_keys:  # 遍历每个观测字段
                stacked = torch.stack([env_out[pad_name][field] for env_out in per_env], dim=0)  # 沿环境维堆叠同名字段
                out[pad_name][field] = stacked  # 写回堆叠后的字段
            tactile_points.append(out[pad_name]["points"])  # 收集该触觉垫的归一化点云
            tactile_points_raw.append(out[pad_name]["points_raw"])  # 收集该触觉垫的原始点云

        out["tactile_points"] = torch.cat(tactile_points, dim=1)  # 沿点维拼接所有触觉垫的归一化点云
        out["tactile_points_raw"] = torch.cat(tactile_points_raw, dim=1)  # 沿点维拼接所有触觉垫的原始点云
        return out  # 返回堆叠后的多环境观测

    def read(self) -> dict[str, dict[str, torch.Tensor] | torch.Tensor]:  # 读取完整触觉观测
        """Return EasySim-style tactile observations plus per-pad summaries."""
        contacts = self.entity.get_contacts(exclude_self_contact=True)  # 获取接触对，排除实体自身内部接触

        if self._single_env:  # 单环境模式直接返回单环境结果
            out: dict[str, dict[str, torch.Tensor] | torch.Tensor] = {}  # 初始化输出字典
            tactile_points = []  # 收集各触觉垫归一化点云
            tactile_points_raw = []  # 收集各触觉垫原始点云
            for pad in self._pads:  # 遍历每个触觉垫
                pad_obs = self._read_pad(pad, contacts, env_index=0)  # 读取单个触觉垫观测
                out[pad.name] = pad_obs  # 按触觉垫名称写入结果
                tactile_points.append(pad_obs["points"])  # 收集归一化点云
                tactile_points_raw.append(pad_obs["points_raw"])  # 收集原始点云
            out["tactile_points"] = torch.cat(tactile_points, dim=0)  # 沿点维拼接所有触觉垫归一化点云
            out["tactile_points_raw"] = torch.cat(tactile_points_raw, dim=0)  # 沿点维拼接所有触觉垫原始点云
            return out  # 返回单环境观测

        per_env = []  # 收集每个环境的观测
        for env_index in range(int(self._solver.n_envs)):  # 遍历所有并行环境
            env_out = {  # 构建当前环境的触觉垫观测字典
                pad.name: self._read_pad(pad, contacts, env_index=env_index)  # 读取当前环境单个触觉垫观测
                for pad in self._pads  # 遍历所有触觉垫
            }  # 当前环境观测字典构建完成
            per_env.append(env_out)  # 追加到环境列表
        return self._stack_env_outputs(per_env)  # 将各环境结果堆叠后返回

    def read_summary(self) -> dict[str, dict[str, torch.Tensor]]:  # 读取轻量级触觉摘要
        """Return compact per-pad contact and force summaries.

        This avoids the full tactile grid/SDF path and is intended for
        low-dimensional RL policies that only consume contact flags and net
        contact-force magnitudes.
        """
        contacts = self.entity.get_contacts(exclude_self_contact=True)  # 获取接触对，排除自身内部接触
        net_force_all = self.entity.get_links_net_contact_force()  # 读取所有连杆净接触力
        out: dict[str, dict[str, torch.Tensor]] = {}  # 初始化摘要输出字典

        for pad in self._pads:  # 遍历每个触觉垫
            if self._single_env:  # 单环境模式
                link_a = contacts["link_a"]  # 接触对第一侧连杆索引
                link_b = contacts["link_b"]  # 接触对第二侧连杆索引
                valid_mask = torch.ones_like(link_a, dtype=torch.bool)  # 单环境下所有接触对均有效
                contact = (  # 判断触觉垫是否参与任意接触
                    valid_mask  # 有效接触掩码
                    & ((link_a == int(pad.link.idx)) | (link_b == int(pad.link.idx)))  # 触觉垫位于任一侧
                ).any()  # 只要存在一对接触即为 True
                force = net_force_all[pad.link_idx_local]  # 触觉垫连杆净接触力
                contact = contact.reshape(1).to(dtype=torch.float32)  # 接触标志转为形状 (1,) 的浮点张量
            else:  # 多环境模式
                link_a = contacts["link_a"]  # 所有环境第一侧连杆索引
                link_b = contacts["link_b"]  # 所有环境第二侧连杆索引
                valid_mask = contacts["valid_mask"]  # 所有环境的有效接触掩码
                contact = (  # 判断各环境触觉垫是否参与接触
                    valid_mask  # 有效接触掩码
                    & ((link_a == int(pad.link.idx)) | (link_b == int(pad.link.idx)))  # 触觉垫位于任一侧
                ).any(dim=-1, keepdim=True)  # 沿接触维归约，输出形状 (E, 1)
                force = net_force_all[:, pad.link_idx_local]  # 各环境触觉垫连杆净接触力
                contact = contact.to(dtype=torch.float32)  # 接触标志转为浮点张量

            out[pad.name] = {  # 写入该触觉垫的摘要
                "contact": contact,  # 接触标志（0 或 1）
                "force": force,  # 连杆净接触力，形状 (3,) 或 (E, 3)，单位牛顿
                "force_norm": torch.linalg.norm(force, dim=-1, keepdim=True),  # 净接触力大小
                "pos": pad.link.get_pos(),  # 触觉垫连杆世界位置
                "quat": pad.link.get_quat(),  # 触觉垫连杆世界姿态四元数
            }  # 摘要字典写入完成

        return out  # 返回所有触觉垫的摘要
