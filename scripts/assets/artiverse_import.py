"""Turn an Artiverse ``urdf_w_collider`` model into a Dexsuite object asset.

Artiverse URDFs (metres, Z-up, one root link, ``link_<pid>_<label>`` / ``joint_<child>_to_<parent>``)
ship placeholder physics: every link has mass 1.0 with a unit-mass geometric inertia tensor placed at the
link (= joint) origin rather than the part's centre of mass, joints
have no ``<dynamics>`` and generic effort limits, and the visual OBJs double as collision meshes
(Genesis turns each into one convex hull, so cavities and slots disappear). The shipped
``collision_meshes/`` are in the raw source frame, not the URDF frame, and are ignored here.

``import_model`` copies the visual OBJ/MTL (+ textures), rewrites inertials (the requested mass
spread uniformly over the convex hull of the link's visuals: consistent CoM and tensor; ``LinkSpec.com``
moves the CoM, e.g. a liquid-filled bottle, transporting the hull tensor there), joint types / limits / efforts / dynamics, and rebuilds every link's
collision set from a :class:`LinkSpec`:

* ``"hull"``       - the visual meshes as-is (one Genesis hull per OBJ);
* ``"merged_hull"``- one convex hull of all visuals, written to ``collision/<link>.obj``;
* ``"coacd"``      - offline CoACD decomposition of the merged visuals, ``collision/<link>/<k>.obj``;
* ``"primitives"`` - hand-authored ``<box>`` / ``<cylinder>`` elements in the link frame;
* ``"none"``       - no collision geometry.

Genesis scales ``<box size>``, prismatic limits, inertials (mass x s^3, inertia x s^5) and mesh
vertices with ``morph.scale``; ``<dynamics>`` values are not scaled. ``LinkSpec.mesh_scale`` stretches one
link's meshes per axis about the visual mesh origin, before the <visual><origin> transform: written as ``<mesh scale>`` on its visuals (and hull-mode
collisions); computed hulls and the inertial use the scaled vertices.
"""  # 模块文档字符串：把 Artiverse 的 urdf_w_collider 模型转换为 Dexsuite 物体资产

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

import math  # 导入 math：三角函数（欧拉角转旋转矩阵）
import os  # 导入 os：读取环境变量
import re  # 导入 re：正则表达式替换
import shutil  # 导入 shutil：文件与目录复制/删除
import xml.etree.ElementTree as ET  # 导入 ElementTree 并简写为 ET：解析与写出 URDF XML
from dataclasses import dataclass, field  # 导入 dataclass/field：定义配置数据类
from pathlib import Path  # 导入 Path：路径操作

import numpy as np  # 导入 NumPy：数值与矩阵运算
import trimesh  # 导入 trimesh：网格加载、凸包与分解

# the Artiverse dataset (huggingface.co/datasets/3dlg-hcvc/artiverse), downloaded; set DEXSUITE_ARTIVERSE_ROOT to its data/ folder（Artiverse 数据集路径，用环境变量覆盖其 data/ 目录）
ARTIVERSE_ROOT = Path(os.environ.get("DEXSUITE_ARTIVERSE_ROOT", "artiverse/data"))  # Artiverse 数据集根目录（默认相对路径）
OBJECTS_ROOT = Path(__file__).resolve().parents[2] / "dexsuite" / "models" / "objects"  # 输出的物体资源根目录


@dataclass(frozen=True)  # 不可变数据类：轴对齐盒体
class Box:  # 基础几何体：盒体
    center: tuple[float, float, float]  # 盒体中心坐标（米）
    size: tuple[float, float, float]  # 盒体三边长（米）
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)  # 绕 x/y/z 的欧拉角（弧度）

    @staticmethod  # 静态方法：由包围盒两角构造盒体
    def from_bounds(lo, hi) -> Box:  # 参数为最小角与最大角
        lo = np.asarray(lo, dtype=float)  # 最小角转为浮点数组
        hi = np.asarray(hi, dtype=float)  # 最大角转为浮点数组
        return Box(tuple((0.5 * (lo + hi)).tolist()), tuple((hi - lo).tolist()))  # 中心取中点、尺寸取差值


@dataclass(frozen=True)  # 不可变数据类：圆柱体
class Cylinder:  # 基础几何体：圆柱
    center: tuple[float, float, float]  # 圆柱中心坐标（米）
    radius: float  # 半径（米）
    length: float  # 长度（米）
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)  # cylinder axis = local z after rpy（旋转后圆柱轴为局部 z 轴）


@dataclass  # 数据类：单个连杆的规格
class LinkSpec:  # 描述质量、碰撞方式与附加可视几何
    mass: float | None = None  # 质量（千克），None 表示保持原值
    collision: str = "hull"  # 碰撞模式：hull/merged_hull/coacd/primitives/none
    primitives: list[Box | Cylinder] = field(default_factory=list)  # primitive 模式下的盒体/圆柱列表
    coacd_threshold: float = 0.05  # CoACD 分解阈值
    coacd_max_hulls: int = 8  # CoACD 最多生成的凸包数
    visual_primitives: list[Box | Cylinder] = field(default_factory=list)  # added parts (also collide)（附加可视几何，同时生成碰撞体）
    visual_rgba: tuple[float, float, float, float] = (0.6, 0.6, 0.6, 1.0)  # 附加可视几何的颜色（RGBA）
    com: tuple[float | None, float | None, float | None] | None = None  # link-frame CoM override; None entries keep the hull's（连杆坐标系质心覆盖，None 分量沿用凸包质心）
    mesh_scale: tuple[float, float, float] | None = None  # per-axis factor on every <mesh> of the link (about the visual mesh origin, before the <visual><origin> transform)（每个轴对网格的缩放系数）


@dataclass  # 数据类：单个关节的规格
class JointSpec:  # 描述关节类型、限位与动力学参数
    type: str | None = None  # 关节类型（如 revolute/fixed），None 表示不修改
    lower: float | None = None  # 下限（米或弧度）
    upper: float | None = None  # 上限（米或弧度）
    effort: float | None = None  # 最大力/力矩
    velocity: float | None = None  # 最大速度
    damping: float | None = None  # 阻尼
    friction: float | None = None  # 摩擦


def _fmt(values) -> str:  # 将数值序列格式化为空格分隔的字符串
    return " ".join(f"{float(v):.6g}" for v in values)  # 每个数保留 6 位有效数字


def _parse_xyz(text: str | None) -> np.ndarray:  # 解析空格分隔的三维向量
    if not text:  # 若文本为空
        return np.zeros(3)  # 返回零向量
    return np.array([float(v) for v in text.split()], dtype=float)  # 拆分并转成浮点数组


def _mesh_scale(mesh_el: ET.Element) -> np.ndarray:  # 读取 <mesh> 元素的 scale 属性
    return _parse_xyz(mesh_el.get("scale")) if mesh_el.get("scale") else np.ones(3)  # 有 scale 则解析，否则返回全 1


def _scale_mesh(mesh_el: ET.Element, scale) -> None:  # 在原有 scale 上再乘以给定缩放
    mesh_el.set("scale", _fmt(_mesh_scale(mesh_el) * np.asarray(scale, dtype=float)))  # 新旧缩放逐分量相乘并写回


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:  # 欧拉角（rpy）转 3×3 旋转矩阵
    r, p, y = rpy  # 拆解绕 x/y/z 的旋转角
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)  # 预先计算各角正余弦
    return np.array(  # 按 Rz*Ry*Rx 顺序构造旋转矩阵
        [  # 旋转矩阵三行
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],  # 第一行
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],  # 第二行
            [-sp, cp * sr, cp * cr],  # 第三行
        ]  # 矩阵行列表结束
    )  # np.array 构造结束


def find_model_urdf(category: str, source: str, model_id: str) -> Path:  # 查找指定 Artiverse 模型的 URDF 文件
    urdfs = sorted((ARTIVERSE_ROOT / category / source / model_id / "urdf_w_collider").glob("*.urdf"))  # 列出该模型目录下所有 URDF
    if len(urdfs) != 1:  # 若文件不唯一
        raise FileNotFoundError(f"expected one URDF for {category}/{source}/{model_id}, found {urdfs}")  # 抛出文件缺失/多余错误
    return urdfs[0]  # 返回唯一的 URDF 路径


def link_visual_mesh(urdf_path: Path, link: ET.Element) -> trimesh.Trimesh:  # 合并连杆的所有可视网格到连杆坐标系
    """All visual meshes of ``link`` merged (``<mesh scale>`` applied), expressed in the link frame."""  # 文档字符串：合并后的可视网格，位于连杆坐标系
    parts = []  # 收集各可视网格
    for vis in link.findall("visual"):  # 遍历每个 <visual> 元素
        origin = vis.find("origin")  # 取得 <origin> 变换
        xyz = _parse_xyz(origin.get("xyz") if origin is not None else None)  # 解析平移
        rot = _rpy_to_matrix(_parse_xyz(origin.get("rpy") if origin is not None else None))  # 解析旋转并转矩阵
        mesh_el = vis.find("geometry/mesh")  # 取得几何中的 <mesh>
        if mesh_el is None:  # 若不是网格几何
            continue  # 跳过
        m = trimesh.load(urdf_path.parent / mesh_el.get("filename"), force="mesh", process=False)  # 加载网格文件
        m = trimesh.Trimesh(vertices=(m.vertices * _mesh_scale(mesh_el)) @ rot.T + xyz, faces=m.faces, process=False)  # 应用缩放、旋转与平移，变换到连杆坐标系
        parts.append(m)  # 收集变换后的网格
    if not parts:  # 若没有任何可视网格
        return trimesh.Trimesh()  # 返回空网格
    return trimesh.util.concatenate(parts)  # 合并所有网格并返回


def _copy_visual(urdf_path: Path, mesh_el: ET.Element, dst_objs: Path) -> None:  # 复制可视网格及其材质与贴图，并改写引用路径
    src = (urdf_path.parent / mesh_el.get("filename")).resolve()  # 源网格的绝对路径
    dst_objs.mkdir(parents=True, exist_ok=True)  # 创建目标 objs 目录
    shutil.copy2(src, dst_objs / src.name)  # 复制网格文件（保留元数据）
    mtl = src.with_suffix(".mtl")  # 同名材质文件路径
    if mtl.exists():  # 若材质文件存在
        shutil.copy2(mtl, dst_objs / mtl.name)  # 复制材质文件
        for line in mtl.read_text(errors="ignore").splitlines():  # 逐行读取材质文件
            if line.strip().lower().startswith("map_"):  # 若是贴图映射行
                tex = (mtl.parent / line.split(None, 1)[1].strip()).resolve()  # 解析贴图文件路径
                if tex.exists():  # 若贴图存在
                    rel = tex.relative_to(src.parent)  # 计算相对源目录的路径
                    (dst_objs / rel).parent.mkdir(parents=True, exist_ok=True)  # 创建贴图目标子目录
                    shutil.copy2(tex, dst_objs / rel)  # 复制贴图
    mesh_el.set("filename", f"objs/{src.name}")  # 将 URDF 中的网格引用改为相对 objs/ 的路径


def _recolor_mtls(dst_objs: Path, by_material: dict[str, tuple], by_file_prefix: dict[str, tuple]) -> None:  # 按材质名或文件名前缀改写 MTL 的 Kd 颜色
    """Rewrite ``Kd`` of the copied MTLs: per material name, or per OBJ stem prefix (wins)."""  # 文档字符串：按材质名或 OBJ 文件名前缀重写 Kd 颜色
    for mtl in sorted(dst_objs.glob("*.mtl")):  # 遍历目标目录的材质文件
        stem = mtl.name.split("__")[0]  # 取文件名中双下划线前的前缀
        file_color = next((c for k, c in by_file_prefix.items() if stem.startswith(k)), None)  # 查找匹配的文件前缀颜色
        out, current = [], None  # 输出行列表与当前材质名
        for line in mtl.read_text(errors="ignore").splitlines():  # 逐行读取材质
            if line.startswith("newmtl "):  # 若定义新材质
                current = line.split(None, 1)[1].strip()  # 记录当前材质名
            elif line.startswith("Kd ") and (file_color or current in by_material):  # 若为漫反射颜色行且需要重着色
                c = file_color or by_material[current]  # 优先使用文件前缀颜色，否则用材质名颜色
                line = f"Kd {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}"  # 重写颜色行
            out.append(line)  # 收集处理后的行
        mtl.write_text("\n".join(out) + "\n")  # 写回材质文件


def _collision_element(*, origin_xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> ET.Element:  # 创建带 origin 的 <collision> 元素
    col = ET.Element("collision")  # 新建 collision 元素
    ET.SubElement(col, "origin", xyz=_fmt(origin_xyz), rpy=_fmt(rpy))  # 添加 origin 子元素
    return col  # 返回 collision 元素


def _mesh_collision(filename: str) -> ET.Element:  # 创建引用网格文件的 <collision> 元素
    col = _collision_element()  # 新建 collision 元素（默认原点）
    geom = ET.SubElement(col, "geometry")  # 添加 geometry 子元素
    ET.SubElement(geom, "mesh", filename=filename)  # 添加 mesh 子元素
    return col  # 返回 collision 元素


def _primitive_collision(prim: Box | Cylinder) -> ET.Element:  # 将基础几何体转换为 <collision> 元素
    col = _collision_element(origin_xyz=prim.center, rpy=prim.rpy)  # 以几何体中心与朝向创建 origin
    geom = ET.SubElement(col, "geometry")  # 添加 geometry 子元素
    if isinstance(prim, Box):  # 若为盒体
        ET.SubElement(geom, "box", size=_fmt(prim.size))  # 添加 box 子元素
    else:  # 否则为圆柱
        ET.SubElement(geom, "cylinder", radius=f"{prim.radius:.6g}", length=f"{prim.length:.6g}")  # 添加 cylinder 子元素
    return col  # 返回 collision 元素


def _rebuild_collisions(urdf_path: Path, link: ET.Element, spec: LinkSpec, dst_dir: Path) -> list[str]:  # 按规格重建连杆的碰撞几何
    name = link.get("name")  # 连杆名称
    visuals = list(link.findall("visual"))  # 收集所有可视元素
    notes: list[str] = []  # 记录处理结果
    for col in link.findall("collision"):  # 遍历原有碰撞元素
        link.remove(col)  # 全部删除（稍后重建）
    if spec.collision == "none":  # 若无碰撞
        return notes  # 直接返回
    if spec.collision == "hull":  # 若使用每个可视网格的凸包
        for vis in visuals:  # 遍历每个可视元素
            col = ET.Element("collision")  # 新建碰撞元素
            origin = vis.find("origin")  # 取得可视元素的 origin
            ET.SubElement(col, "origin", xyz=origin.get("xyz", "0 0 0"), rpy=origin.get("rpy", "0 0 0"))  # 复用可视 origin
            geom = ET.SubElement(col, "geometry")  # 添加 geometry
            src_mesh = vis.find("geometry/mesh")  # 取得可视网格元素
            mesh_el = ET.SubElement(geom, "mesh", filename=src_mesh.get("filename"))  # 添加 mesh 引用
            if src_mesh.get("scale"):  # 若网格带有缩放
                mesh_el.set("scale", src_mesh.get("scale"))  # 同步缩放
            link.append(col)  # 将碰撞元素加入连杆
        notes.append(f"{name}: {len(visuals)} visual hull(s)")  # 记录可视凸包数量
        return notes  # 返回
    if spec.collision == "primitives":  # 若使用基础几何体
        for prim in spec.primitives:  # 遍历各几何体
            link.append(_primitive_collision(prim))  # 添加对应碰撞元素
        notes.append(f"{name}: {len(spec.primitives)} primitive(s)")  # 记录几何体数量
        return notes  # 返回
    merged = link_visual_mesh(urdf_path, link)  # 合并可视网格，供合并凸包/CoACD 使用
    if spec.collision == "merged_hull":  # 若使用合并凸包
        hull = merged.convex_hull  # 求合并网格的凸包
        out = dst_dir / "collision" / f"{name}.obj"  # 凸包输出路径
        out.parent.mkdir(parents=True, exist_ok=True)  # 创建碰撞目录
        hull.export(out)  # 导出凸包网格
        link.append(_mesh_collision(f"collision/{name}.obj"))  # 添加引用该网格的碰撞元素
        notes.append(f"{name}: merged hull ({len(hull.faces)} faces)")  # 记录面数
        return notes  # 返回
    if spec.collision == "coacd":  # 若使用 CoACD 分解
        import coacd  # 延迟导入 CoACD 库（仅此模式需要）

        coacd.set_log_level("error")  # 仅输出错误级别日志
        parts = coacd.run_coacd(  # 运行 CoACD 凸分解
            coacd.Mesh(np.asarray(merged.vertices, dtype=np.float64), np.asarray(merged.faces, dtype=np.int64)),  # 输入合并网格
            threshold=spec.coacd_threshold,  # 分解阈值
            max_convex_hull=spec.coacd_max_hulls,  # 最多凸包数
            seed=0,  # 固定随机种子以保证可复现
        )  # CoACD 调用结束
        out_dir = dst_dir / "collision" / name  # 分解结果输出目录
        if out_dir.exists():  # 若目录已存在
            shutil.rmtree(out_dir)  # 先删除旧结果
        out_dir.mkdir(parents=True)  # 创建输出目录
        for k, (v, f) in enumerate(parts):  # 遍历每个分解块
            piece = trimesh.Trimesh(vertices=v, faces=f, process=False).convex_hull  # 将分解块转为凸包
            piece.export(out_dir / f"{name}_{k}.obj")  # stems must be unique: Genesis keys mesh assets by basename（导出；文件名必须唯一，Genesis 以文件名词干作为资源键）
            link.append(_mesh_collision(f"collision/{name}/{name}_{k}.obj"))  # 添加引用该分块的碰撞元素
        notes.append(f"{name}: {len(parts)} CoACD piece(s), threshold {spec.coacd_threshold}")  # 记录分块数量
        return notes  # 返回
    raise ValueError(f"unknown collision mode {spec.collision!r} for link {name}")  # 未知模式则报错


def _add_visual_primitives(link: ET.Element, spec: LinkSpec) -> None:  # 为连杆添加附加可视几何及其碰撞体
    for i, prim in enumerate(spec.visual_primitives):  # 遍历附加几何体
        vis = ET.Element("visual")  # 新建可视元素
        ET.SubElement(vis, "origin", xyz=_fmt(prim.center), rpy=_fmt(prim.rpy))  # 设置其 origin
        geom = ET.SubElement(vis, "geometry")  # 添加 geometry
        if isinstance(prim, Box):  # 若为盒体
            ET.SubElement(geom, "box", size=_fmt(prim.size))  # 添加 box
        else:  # 否则为圆柱
            ET.SubElement(geom, "cylinder", radius=f"{prim.radius:.6g}", length=f"{prim.length:.6g}")  # 添加 cylinder
        mat = ET.SubElement(vis, "material", name=f"{link.get('name')}_added_{i}")  # 添加带唯一名称的材质
        ET.SubElement(mat, "color", rgba=_fmt(spec.visual_rgba))  # 设置材质颜色
        link.append(vis)  # 将可视元素加入连杆
        link.append(_primitive_collision(prim))  # 同时添加对应碰撞体


def _apply_inertial(link: ET.Element, mass: float | None, merged: trimesh.Trimesh | None, com=None) -> None:  # 用一致的惯性参数替换占位值
    """Replace the placeholder inertial with a consistent one: the requested mass distributed uniformly over the
    convex hull of the link's visuals (origin at the hull's centre of mass, tensor about it). With ``com`` the
    origin moves there and the hull tensor is transported by the parallel-axis theorem."""  # 文档字符串：基于可视凸包均匀分布质量生成惯性参数
    inertial = link.find("inertial")  # 取得惯性元素
    if inertial is None or mass is None:  # 若没有惯性元素或未指定质量
        return  # 不处理
    if merged is None or len(merged.vertices) < 4:  # 若网格信息不足
        inertial.find("mass").set("value", f"{float(mass):.6g}")  # 仅设置质量
        return  # 返回
    hull = merged.convex_hull  # 计算可视网格凸包
    if hull.volume <= 1e-12:  # 若凸包体积退化
        inertial.find("mass").set("value", f"{float(mass):.6g}")  # 仅设置质量
        return  # 返回
    tensor = hull.moment_inertia * (float(mass) / hull.volume)  # trimesh assumes unit density（trimesh 假设单位密度，按质量缩放惯量）
    center = np.asarray(hull.center_mass, dtype=float)  # 凸包质心
    if com is not None:  # 若指定了质心覆盖
        center = np.array([hull.center_mass[k] if v is None else float(v) for k, v in enumerate(com)])  # 逐分量取覆盖值或凸包值
        d = center - hull.center_mass  # 质心平移向量
        tensor = tensor + float(mass) * (np.dot(d, d) * np.eye(3) - np.outer(d, d))  # 用平行轴定理平移惯量
    origin = inertial.find("origin")  # 取得惯性 origin
    if origin is None:  # 若不存在
        origin = ET.SubElement(inertial, "origin")  # 创建 origin
    origin.set("xyz", _fmt(center))  # 写入质心位置
    origin.set("rpy", "0 0 0")  # 朝向置零
    inertial.find("mass").set("value", f"{float(mass):.6g}")  # 写入质量
    inertia = inertial.find("inertia")  # 取得惯量张量元素
    for key, (i, j) in {"ixx": (0, 0), "ixy": (0, 1), "ixz": (0, 2), "iyy": (1, 1), "iyz": (1, 2), "izz": (2, 2)}.items():  # 遍历六个独立分量
        inertia.set(key, f"{float(tensor[i, j]):.6g}")  # 写入对应张量分量


def _apply_joint(joint: ET.Element, spec: JointSpec) -> None:  # 按规格改写关节类型、限位与动力学
    for attr in list(joint.attrib):  # 遍历关节属性
        if attr.startswith("artiverse_"):  # 若是 Artiverse 私有属性
            del joint.attrib[attr]  # 删除
    if spec.type is not None:  # 若指定了关节类型
        joint.set("type", spec.type)  # 写入类型
        if spec.type == "fixed":  # 若为固定关节
            for tag in ("axis", "limit", "dynamics"):  # 这些子元素对固定关节无意义
                el = joint.find(tag)  # 查找子元素
                if el is not None:  # 若存在
                    joint.remove(el)  # 删除
            return  # 固定关节无需其余处理
    limit = joint.find("limit")  # 取得限位元素
    if limit is None and any(v is not None for v in (spec.lower, spec.upper, spec.effort, spec.velocity)):  # 若无限位但需要限位
        limit = ET.SubElement(joint, "limit")  # 创建限位元素
    if limit is not None:  # 若限位元素存在
        if spec.lower is not None:  # 若指定下限
            limit.set("lower", f"{spec.lower:.6g}")  # 写入下限
        if spec.upper is not None:  # 若指定上限
            limit.set("upper", f"{spec.upper:.6g}")  # 写入上限
        if spec.effort is not None:  # 若指定最大力/力矩
            limit.set("effort", f"{spec.effort:.6g}")  # 写入
        if spec.velocity is not None:  # 若指定最大速度
            limit.set("velocity", f"{spec.velocity:.6g}")  # 写入
    if spec.damping is not None or spec.friction is not None:  # 若需要动力学参数
        dyn = joint.find("dynamics")  # 取得动力学元素
        if dyn is None:  # 若不存在
            dyn = ET.SubElement(joint, "dynamics")  # 创建
        dyn.set("damping", f"{spec.damping or 0.0:.6g}")  # 写入阻尼（默认 0）
        dyn.set("friction", f"{spec.friction or 0.0:.6g}")  # 写入摩擦（默认 0）


def import_model(  # 主入口：把一个 Artiverse 模型转换为 Dexsuite 资产
    src_urdf: Path,  # 源 URDF 路径
    dst_dir: Path,  # 输出目录
    name: str,  # 资产名称
    *,  # 以下参数仅限关键字传入
    links: dict[str, LinkSpec],  # 连杆名称到规格的映射
    joints: dict[str, JointSpec],  # 关节名称到规格的映射
    attribution: str,  # 来源声明文本
    default_link: LinkSpec | None = None,  # 未列出连杆使用的默认规格
    mtl_colors: dict[str, tuple] | None = None,  # 按材质名重着色
    mtl_colors_by_file: dict[str, tuple] | None = None,  # 按文件名前缀重着色
) -> Path:  # 返回写出的 URDF 路径
    """Write ``dst_dir/<name>.urdf`` (+ ``objs/``, ``collision/``, ``ATTRIBUTION.txt``) and return its path."""  # 文档字符串：写出 URDF、网格、碰撞与来源文件并返回路径
    src_urdf = Path(src_urdf)  # 确保源路径为 Path
    if Path(dst_dir).is_symlink():  # 若输出目录是符号链接
        raise ValueError(f"refusing to write through a symlink: {dst_dir}")  # 拒绝写入
    dst_dir = Path(dst_dir).resolve()  # 解析为绝对路径
    if dst_dir.parent.parent != OBJECTS_ROOT.resolve():  # 若不在 objects/<组>/<名称> 结构下
        raise ValueError(f"refusing to write outside {OBJECTS_ROOT}/<group>/<name>: {dst_dir}")  # 拒绝越界写入
    if dst_dir.exists():  # 若目录已存在
        shutil.rmtree(dst_dir)  # 清空旧目录
    dst_dir.mkdir(parents=True)  # 创建输出目录
    tree = ET.parse(src_urdf)  # 解析源 URDF
    robot = tree.getroot()  # 取得根元素
    robot.set("name", name)  # 设置机器人名称

    link_names = [l.get("name") for l in robot.findall("link")]  # 收集所有连杆名
    unknown = set(links) - set(link_names)  # 找出规格中不存在的连杆
    if unknown:  # 若有未知连杆
        raise KeyError(f"unknown links {sorted(unknown)}; model has {link_names}")  # 报错
    joint_names = [j.get("name") for j in robot.findall("joint")]  # 收集所有关节名
    unknown = set(joints) - set(joint_names)  # 找出规格中不存在的关节
    if unknown:  # 若有未知关节
        raise KeyError(f"unknown joints {sorted(unknown)}; model has {joint_names}")  # 报错

    report: list[str] = [f"# {name} <- {src_urdf}"]  # 报告首行：资产名与来源
    for link in robot.findall("link"):  # 遍历每个连杆
        lname = link.get("name")  # 连杆名
        spec = links.get(lname, default_link or LinkSpec())  # 取得对应规格或默认规格
        for vis in link.findall("visual"):  # 遍历可视元素
            mesh_el = vis.find("geometry/mesh")  # 取得网格元素
            if mesh_el is not None:  # 若为网格
                _copy_visual(src_urdf, mesh_el, dst_dir / "objs")  # 复制网格并改写路径
                if spec.mesh_scale is not None:  # 若指定网格缩放
                    _scale_mesh(mesh_el, spec.mesh_scale)  # 应用缩放
        # collisions may reference the source visuals: rebuild before rewriting paths（碰撞可能引用源可视网格：在改写路径前重建）
        merged = link_visual_mesh(src_urdf, link)  # 合并连杆可视网格
        report.extend(_rebuild_collisions(src_urdf, link, spec, dst_dir))  # 重建碰撞并记录
        _add_visual_primitives(link, spec)  # 添加附加可视几何
        _apply_inertial(link, spec.mass, merged, spec.com)  # 写入惯性参数
        if len(merged.vertices):  # 若网格有效
            lo, hi = merged.bounds  # 取得包围盒
            report.append(  # 记录连杆质量与包围盒
                f"  {lname}: mass {spec.mass}, visual bounds (link frame) lo {np.round(lo, 4).tolist()} hi {np.round(hi, 4).tolist()}"  # 连杆名、质量与包围盒下/上界
                + (f", mesh scale {list(spec.mesh_scale)}" if spec.mesh_scale is not None else "")  # 若有缩放则附加缩放信息
            )  # report.append 结束
    if mtl_colors or mtl_colors_by_file:  # 若需要重着色
        _recolor_mtls(dst_dir / "objs", mtl_colors or {}, mtl_colors_by_file or {})  # 改写材质颜色
        report.append(f"  recoloured MTLs: materials {sorted((mtl_colors or {}))}, files {sorted((mtl_colors_by_file or {}))}")  # 记录重着色信息
    for joint in robot.findall("joint"):  # 遍历每个关节
        jname = joint.get("name")  # 关节名
        if jname in joints:  # 若规格中存在该关节
            _apply_joint(joint, joints[jname])  # 应用规格
        lim = joint.find("limit")  # 取得限位元素
        dyn = joint.find("dynamics")  # 取得动力学元素
        report.append(  # 记录关节信息
            f"  {jname}: {joint.get('type')} {joint.find('parent').get('link')} -> {joint.find('child').get('link')}"  # 关节名、类型与父子连杆
            + (f" limits [{lim.get('lower')}, {lim.get('upper')}] effort {lim.get('effort')}" if lim is not None else "")  # 附加限位信息
            + (f" damping {dyn.get('damping')} friction {dyn.get('friction')}" if dyn is not None else "")  # 附加动力学信息
        )  # report.append 结束
    mesh_files = [m.get("filename") for m in robot.iter("mesh")]  # 收集所有网格引用
    by_stem: dict[str, set[str]] = {}  # 按文件名词干分组
    for f in mesh_files:  # 遍历网格引用
        by_stem.setdefault(Path(f).stem, set()).add(f)  # 归入对应词干集合
    clashes = {k: sorted(v) for k, v in by_stem.items() if len(v) > 1}  # 找出词干冲突
    if clashes:  # 若有冲突
        raise ValueError(f"mesh basenames must be unique (Genesis keys assets by stem): {clashes}")  # 报错（Genesis 以词干为键）
    ET.indent(tree, space="  ")  # 以两个空格缩进美化 XML
    out = dst_dir / f"{name}.urdf"  # 输出 URDF 路径
    tree.write(out, encoding="utf-8", xml_declaration=True)  # 写出 URDF
    (dst_dir / "ATTRIBUTION.txt").write_text(attribution.strip() + "\n")  # 写出来源声明
    (dst_dir / "IMPORT_REPORT.txt").write_text("\n".join(report) + "\n")  # 写出导入报告
    print("\n".join(report))  # 打印报告
    print(f"wrote {out}")  # 打印输出路径
    return out  # 返回 URDF 路径


def attribution_text(category: str, source: str, model_id: str, note: str) -> str:  # 生成标准来源声明文本
    return f"""Source: Artiverse (3dlg-hcvc/artiverse, Hugging Face), model {category}/{source}/{model_id}
Viewer: https://aspis.cmpt.sfu.ca/artiverse_viewer/#/m/{category}/{source}/{model_id}
Licence: as the upstream {source} asset (see the Artiverse dataset card); research use.
Generated by scripts/assets/{note}; visual OBJ/MTL copied (Kd recoloured where noted), physics and collision rewritten.
"""  # 来源声明字符串结束


def strip_artiverse_ids(text: str) -> str:  # 将文本中的长十六进制 ID 截断为前 8 位
    return re.sub(r"[0-9a-f]{32,64}", lambda m: m.group(0)[:8], text)  # 用正则替换 32~64 位十六进制串
