"""Rubber duck (Genesis assets/meshes/duck, textured) -> task/duck, the object of pick_place_duck.

Genesis' textured rubber duck (genesis/assets/meshes/duck/duck.obj, Y-up, beak +Z, file units) ->
task/duck: duck.xml + duck/{textured.obj,textured.mtl,texture_map.png,collision_K.stl} + ATTRIBUTION.txt + IMPORT_REPORT.txt.
Duck frame: x = beak direction, y = duck's left, z = up; origin = COM of the solid collision union.
Collision: 5 convex hulls cut from the mesh's own shells (head + eyes, beak, left wing, right wing, body; no CoACD),
each quadric-decimated to <= MAX_F faces and re-hulled, so Genesis neither decimates nor decomposes them.
Deterministic. Usage (from the Dexsuite root; on the shared node cap the BLAS threads):
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -I scripts/assets/make_duck.py [out_dir] [length_m] [max_hull_faces]
"""  # 模块文档字符串：将 Genesis 自带贴图橡皮鸭转换为 task/duck 资产
import hashlib, os, shutil, sys  # 导入哈希、路径/文件操作与命令行参数模块
from pathlib import Path  # 导入 Path：路径处理
import numpy as np, trimesh  # 导入 NumPy 数值计算与 trimesh 网格处理
import genesis as gs  # 导入 Genesis 仿真引擎（用于定位内置资源目录）

SRC = os.path.join(gs.utils.get_assets_dir(), "meshes", "duck")  # 源资源目录：Genesis 内置的 duck 网格目录
REPO = Path(__file__).resolve().parents[2]  # 仓库根目录（本文件向上三级）
OUT = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "dexsuite" / "models" / "objects" / "task" / "duck")  # 输出目录：可由第一个命令行参数覆盖
LENGTH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.090      # beak tip -> tail tip（目标长度：喙尖到尾部，米）
MAX_F = int(sys.argv[3]) if len(sys.argv) > 3 else 300            # faces per collision hull (Genesis decimates > 500)（每个碰撞凸包的最大面数）
MASS = 0.040  # 鸭子总质量（千克）
FRICTION = 1.0  # 碰撞摩擦系数
NECK_YF, OVERLAP_YF = 88.0, 8.0                                     # file units (Y up): head above, body below (+8 overlap)（文件坐标 Y 向上：头部在此高度以上，身体以下，重叠 8）
P = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)             # duck x = file Z, duck y = file X, duck z = file Y（文件坐标到鸭子坐标的轴映射矩阵）
HEAD_LOCAL = (0.010, 0.0, 0.0214)                                   # = pick_place_duck.HEAD_LOCAL (report only)（头部中心，米，仅用于报告）
PINCH_BAND_Z = (0.016, 0.026)                                       # cheek pinch band, aim HEAD_LOCAL z (report only)（脸颊夹持高度带，仅用于报告）

raw = trimesh.load(f"{SRC}/duck.obj", force="mesh", process=False)  # 加载源 OBJ 为单个网格（不做预处理）
w = trimesh.Trimesh(np.asarray(raw.vertices), np.asarray(raw.faces), process=True)  # 构建可处理的网格
w.merge_vertices(merge_tex=True, merge_norm=True)  # 合并重复顶点，同时合并纹理与法线
body_shell, beak, wing_a, wing_b, eye_a, eye_b = sorted(w.split(only_watertight=False), key=lambda c: -len(c.faces))  # 按面数降序拆分网格，得到身体壳、喙、双翅、双眼
S = LENGTH / w.extents[2]  # 缩放系数：目标长度 / 源模型长度（沿文件 z 轴）
to_duck = lambda v: (np.asarray(v) @ P.T) * S  # 将文件坐标变换为鸭子坐标并缩放到米
V0 = body_shell.vertices  # 身体壳的顶点数组（文件坐标）
parts = {  # 按部件切分的顶点集合
    "head": np.vstack([V0[V0[:, 1] >= NECK_YF], eye_a.vertices, eye_b.vertices]),  # 头部：身体壳高于颈部截面的顶点 + 两只眼睛
    "beak": beak.vertices,  # 喙部顶点
    "wing_left": wing_a.vertices if wing_a.vertices[:, 0].mean() > 0 else wing_b.vertices,   # file +X = duck +y (left)（文件 +X 对应鸭子左侧，取平均 x>0 的翅膀）
    "wing_right": wing_b.vertices if wing_a.vertices[:, 0].mean() > 0 else wing_a.vertices,  # 右侧翅膀（与左侧相反）
    "body": V0[V0[:, 1] <= NECK_YF + OVERLAP_YF],  # 身体：低于颈部截面加重叠量的顶点
}  # parts 字典结束

import fast_simplification  # 导入快速网格简化库（用于凸包降面）
def simplify_hull(pts, max_f):  # 对点集凸包做二次误差简化，并再次求凸包
    """Quadric-decimate the hull to <= max_f faces (fast_simplification, agg 2), then re-hull."""  # 文档字符串：将凸包简化到不超过 max_f 个面后再求凸包
    h = trimesh.convex.convex_hull(pts)  # 计算点集凸包
    if len(h.faces) <= max_f:  # 若面数已满足上限
        return h  # 直接返回
    v, f = fast_simplification.simplify(h.vertices.astype(np.float32), h.faces.astype(np.int64),  # 对凸包顶点与面做简化
                                        target_reduction=1 - max_f / len(h.faces), agg=2)  # 目标减少比例，聚合方式 2
    return trimesh.convex.convex_hull(v.astype(float))  # 对简化结果再次求凸包并返回

hulls = {k: simplify_hull(to_duck(v), MAX_F) for k, v in parts.items()}  # 每个部件的简化凸包（鸭子坐标）
full = {k: trimesh.convex.convex_hull(to_duck(v)) for k, v in parts.items()}  # 每个部件的完整凸包（用于误差评估）
loss = {}  # 简化误差字典
for k in hulls:   # deviation of the simplified hull from the full hull (surface samples of the full hull)（逐部件比较简化凸包与完整凸包）
    pq = trimesh.proximity.ProximityQuery(hulls[k])  # 建立到简化凸包的最近点查询
    dd = pq.signed_distance(trimesh.sample.sample_surface(full[k], 20000, seed=1)[0])  # >0: full surface inside simplified（在完整凸包表面采样并计算有符号距离）
    loss[k] = dict(inward_mm=round(float(np.clip(-dd, 0, None).max() * 1e3), 2), outward_mm=round(float(np.clip(dd, 0, None).max() * 1e3), 2))  # 记录向内/向外最大偏差（毫米）

# solid union on a 0.5 mm grid -> volume, COM, inertia (uniform density scaled to MASS)（0.5 mm 网格上的实体并集：体积、质心、惯量）
lo = np.min([h.bounds[0] for h in hulls.values()], 0); hi = np.max([h.bounds[1] for h in hulls.values()], 0)  # 所有凸包的整体包围盒下界与上界
g = 0.0005  # 网格间距（米，即 0.5 mm）
axes = [np.arange(lo[i] + g / 2, hi[i], g) for i in range(3)]  # 每个轴的网格坐标序列（取单元中心）
X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)  # 生成所有网格点坐标
inside = np.zeros(len(X), bool)  # 标记每个网格点是否在实体内
for h in hulls.values():  # 遍历所有凸包
    n = h.face_normals; off = np.einsum("ij,ij->i", n, h.triangles[:, 0])  # 面法线与平面偏移量
    inside |= np.all(X @ n.T <= off + 1e-12, axis=1)  # 若点位于所有半空间内侧，则标记为内部（取并集）
Pin = X[inside]; vol = len(Pin) * g ** 3; com = Pin.mean(0); r = Pin - com  # 内部点、体积、质心与相对质心的坐标
I = MASS / len(Pin) * (np.eye(3) * np.sum(r * r) - r.T @ r)  # 以总质量归一化的惯性张量

os.makedirs(os.path.join(OUT, "duck"), exist_ok=True)  # 创建输出子目录 duck/
for i, (k, h) in enumerate(hulls.items()):  # 逐部件导出碰撞网格
    hh = h.copy(); hh.apply_translation(-com); hh.export(os.path.join(OUT, "duck", f"collision_{i}.stl"))  # 平移到质心原点并导出 STL
# visual: rewrite only the vertex lines (UVs / faces untouched)（可视网格：仅重写顶点行，UV 与面保持不变）
lines = open(f"{SRC}/duck.obj").read().splitlines()  # 读取源 OBJ 的所有行
outl = ["# duck (Genesis assets/meshes/duck/duck.obj) in the duck frame, metres, origin at the COM"]  # 输出 OBJ 的首行注释
for ln in lines:  # 逐行处理源 OBJ
    if ln.startswith("mtllib"):  # 若为材质库引用行
        outl.append("mtllib textured.mtl")  # 改为引用新的材质文件名
    elif ln.startswith("v "):  # 若为顶点行
        v = np.array([float(t) for t in ln.split()[1:4]])  # 解析顶点坐标
        x, y, z = to_duck(v) - com  # 变换到鸭子坐标并平移到质心原点
        outl.append(f"v {x:.8f} {y:.8f} {z:.8f}")  # 以 8 位小数写出新顶点
    elif ln.startswith("#"):  # 若为注释行
        continue  # 丢弃原注释
    else:  # 其余行（VT、VN、F 等）
        outl.append(ln)  # 原样保留
open(os.path.join(OUT, "duck", "textured.obj"), "w").write("\n".join(outl) + "\n")  # 写出重写后的可视 OBJ
mtl = open(f"{SRC}/material.mtl").read().replace("material_0.png", "texture_map.png")  # 读取材质文件并改贴图文件名
open(os.path.join(OUT, "duck", "textured.mtl"), "w").write(mtl)  # 写出新材质文件
shutil.copyfile(f"{SRC}/material_0.png", os.path.join(OUT, "duck", "texture_map.png"))  # 复制贴图文件

col = "\n".join(f'    <mesh name="duck_collision_mesh_{i}" file="duck/collision_{i}.stl" />' for i in range(len(hulls)))  # 生成 MJCF 碰撞网格资源声明
geoms = "\n".join(f'      <geom name="duck_collision_geom_{i}" type="mesh" mesh="duck_collision_mesh_{i}" contype="1" conaffinity="1" group="3" friction="{FRICTION} 0.005 0.0001" />'  # 生成 MJCF 碰撞几何声明
                  for i in range(len(hulls)))  # 对每个碰撞凸包生成一条声明
fi = f"{I[0,0]:.6e} {I[1,1]:.6e} {I[2,2]:.6e} {I[0,1]:.6e} {I[0,2]:.6e} {I[1,2]:.6e}"  # 将惯性张量六个分量格式化为字符串
# 内嵌 MJCF 模型文本（含注释、资源、世界体、惯性、可视与碰撞几何）
xml = f"""<mujoco model="duck">
  <!-- Rubber duck for pick_place_duck. Frame: x beak, y left, z up, origin = COM; {LENGTH*100:.1f} cm long.
       Collision: {len(hulls)} convex hulls (head, beak, left wing, right wing, body). Generated by scripts/assets/make_duck.py. -->
  <compiler angle="radian" />
  <asset>
    <texture name="duck_texture" type="2d" file="duck/texture_map.png" />
    <material name="duck_material" texture="duck_texture" />
    <mesh name="duck_visual_mesh" file="duck/textured.obj" inertia="shell" />
{col}
  </asset>
  <worldbody>
    <body name="duck" pos="0 0 0">
      <freejoint name="duck_joint" />
      <inertial pos="0 0 0" mass="{MASS}" fullinertia="{fi}" />
      <geom name="duck_visual_geom" type="mesh" mesh="duck_visual_mesh" material="duck_material" contype="0" conaffinity="0" group="0" />
{geoms}
    </body>
  </worldbody>
</mujoco>
"""  # 内嵌 MJCF 字符串结束
open(os.path.join(OUT, "duck.xml"), "w").write(xml)  # 写出 MJCF 模型文件
allv = np.vstack([h.vertices for h in hulls.values()]) - com  # 汇总所有碰撞凸包顶点并平移到质心原点

# head numbers for the controller (visual surface, duck frame, COM origin)（供控制器使用的头部数值：可视表面、鸭子坐标、质心原点）
body_vis = trimesh.Trimesh(to_duck(body_shell.vertices) - com, body_shell.faces, process=False)  # 身体壳可视网格（鸭子坐标）
all_vis = trimesh.Trimesh(to_duck(w.vertices) - com, w.faces, process=False)  # 整只鸭子可视网格（鸭子坐标）


def head_slice(z):  # 取头部在给定高度的水平截面线段
    """Segments (n, 2, 3) of the head's horizontal cross-section at height z (x > -20 mm drops the tail)."""  # 文档字符串：头部水平截面的线段数组
    s = trimesh.intersections.mesh_plane(body_vis, [0, 0, 1], [0, 0, z])  # 用水平面切割身体可视网格
    return s[(s[:, :, 0] > -0.02).all(1)]  # 只保留 x>-0.02 m 的部分（去掉尾部）


def cheeks_at(s, x0):  # 求截面与 x=x0 平面交点的左右脸颊 y 值
    """(right, left) cheek y where the cross-section s crosses x = x0."""  # 文档字符串：返回交点的最小与最大 y
    a, b = s[:, 0], s[:, 1]  # 每条线段的起点与终点
    m = (a[:, 0] - x0) * (b[:, 0] - x0) <= 0  # 筛选跨越 x=x0 的线段
    dx = b[m, 0] - a[m, 0]  # 线段在 x 方向的增量
    t = np.divide(x0 - a[m, 0], dx, out=np.zeros_like(dx), where=np.abs(dx) > 1e-12)  # 计算交点参数，避免除零
    y = a[m, 1] + t * (b[m, 1] - a[m, 1])  # 线性插值得到交点 y
    return y.min(), y.max()  # 返回最小与最大 y（左右脸颊）


s_aim = head_slice(HEAD_LOCAL[2])  # 目标高度处的头部截面
width_aim = float(np.ptp(s_aim[:, :, 1]))  # 目标高度处脸颊间宽度
x_back, x_face = float(s_aim[:, :, 0].min()), float(s_aim[:, :, 0].max())  # 目标高度处头部的后缘与面部 x 位置
width_min = min(float(np.ptp(head_slice(z)[:, :, 1])) for z in np.arange(0.0138, 0.02901, 0.0002))  # 高度带内的最小脸颊间宽度
xs = np.arange(-0.010, 0.0301, 0.0005)  # 待扫描的 x 坐标序列


def flat_span(zs):  # 求脸颊保持足够平坦的 x 区间
    """x span around HEAD_LOCAL x where both cheeks stay >= 19 mm from the midplane at every height in zs."""  # 文档字符串：各高度下两颊距中面均不小于 19 mm 的 x 区间
    half = np.array([[min(-yr, yl) for yr, yl in (cheeks_at(head_slice(z), x) for x in xs)] for z in zs]).min(0)  # 各高度、各 x 下的半宽，取最小
    i0 = i1 = int(np.argmin(np.abs(xs - HEAD_LOCAL[0])))  # 从头部中心对应索引开始向两侧扩展
    if half[i0] < 0.019:  # 若中心处已不足 19 mm
        return float("nan"), float("nan")  # 返回无效区间
    while i0 > 0 and half[i0 - 1] >= 0.019:  # 向左扩展直到低于阈值
        i0 -= 1  # 左边界左移
    while i1 < len(xs) - 1 and half[i1 + 1] >= 0.019:  # 向右扩展直到低于阈值
        i1 += 1  # 右边界右移
    return xs[i0], xs[i1]  # 返回平坦区间的左右端点


flat_aim, flat_band = flat_span([HEAD_LOCAL[2]]), flat_span(np.arange(0.016, 0.02901, 0.001))  # 目标高度与高度带上的平坦区间
rmi = trimesh.ray.ray_triangle.RayMeshIntersector(all_vis)  # 建立对整只鸭子的射线求交器


def body_top(ya):  # 求脸颊下方身体/翅膀的最高表面高度
    """Highest body / wing surface under the cheek-pinch fingertips: rays from above at |y| = ya, x in [-16, 36] mm."""  # 文档字符串：从上方发射射线测量身体顶部
    o = np.array([[x, sgn * ya, 0.1] for x in np.arange(-0.016, 0.0365, 0.002) for sgn in (1.0, -1.0)])  # 射线起点（从上方垂直向下）
    loc, _, _ = rmi.intersects_location(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)), multiple_hits=True)  # 计算射线与网格的所有交点
    return float(loc[:, 2].max()) if len(loc) else float("nan")  # 返回最高交点 z，无交点则返回 NaN


bk = hulls["beak"].bounds - com  # 喙部凸包包围盒（相对质心）
hd = hulls["head"].bounds - com  # 头部凸包包围盒（相对质心）
mm = lambda a: ", ".join(f"{1e3 * float(t):+.1f}" for t in np.ravel(a))  # 将坐标格式化为带符号的毫米字符串
ext = 1e3 * (to_duck(w.vertices).max(0) - to_duck(w.vertices).min(0))  # 可视网格外形尺寸（毫米）
report = [  # 导入报告文本的各行
    f"# duck <- {SRC}/duck.obj (Genesis {getattr(gs, '__version__', '?')}), built by scripts/assets/make_duck.py",  # 来源与生成脚本
    f"length {LENGTH:.3f} m beak to tail: scale S = {LENGTH:.3f} / {w.extents[2]:.4f} = {S:.4e} m per file unit",  # 长度与缩放系数
    "duck frame: x beak, y the duck's left, z up; v_duck = S*(Zf, Xf, Yf) - c (file is Y-up, beak +Z), MJCF body unrotated",  # 坐标系与变换公式
    "centre of mass (the origin, collision union) c = (" + ", ".join(f"{1e3 * t:+.3f}" for t in com) + ") mm in the scaled file axes",  # 质心坐标
    f"visual extents {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm (length x width x height)",  # 可视外形尺寸
    f"collision bounds (mm): x [{mm(allv[:, 0].min())}, {mm(allv[:, 0].max())}] y [{mm(allv[:, 1].min())}, {mm(allv[:, 1].max())}]"  # 碰撞包围盒 x/y 范围
    f" z [{mm(allv[:, 2].min())}, {mm(allv[:, 2].max())}]",  # 碰撞包围盒 z 范围
    f"bottom {-1e3 * allv[:, 2].min():.2f} mm below the COM; xy radius {1e3 * np.linalg.norm(allv[:, :2], axis=1).max():.1f} mm (tail tip)",  # 底部高度与水平半径
    f"collision: {len(hulls)} convex hulls from the mesh's shells (no CoACD), <= {MAX_F} faces each (fast_simplification agg 2, re-hulled);"  # 碰撞体数量与简化方式
    f" head = body shell file Y >= {NECK_YF:g} + both eyes, body = body shell file Y <= {NECK_YF + OVERLAP_YF:g}",  # 头部与身体的切分规则
]  # report 列表结束
report += [f"  collision_{i} {k}: {len(h.vertices)} verts, {len(h.faces)} faces, simplification vs full hull: inward {loss[k]['inward_mm']} mm,"  # 各碰撞凸包的顶点/面数与向内误差
           f" outward {loss[k]['outward_mm']} mm" for i, (k, h) in enumerate(hulls.items())]  # 向外误差
report += [  # 追加物理与头部相关报告
    f"solid union (0.5 mm grid) {vol * 1e6:.1f} cm3; mass {MASS:.3f} kg (uniform density {MASS / vol:.0f} kg/m3); friction {FRICTION} 0.005 0.0001",  # 体积、质量与摩擦
    f"inertia at the COM (kg m2): Ixx {I[0, 0]:.4e} Iyy {I[1, 1]:.4e} Izz {I[2, 2]:.4e} Ixy {I[0, 1]:.2e} Ixz {I[0, 2]:.4e} Iyz {I[1, 2]:.2e}",  # 质心处惯性张量
    "head, for the controller (visual surface, duck frame, COM origin):",  # 头部信息标题
    f"  head centre HEAD_LOCAL ({mm(HEAD_LOCAL)}) mm: centre of the widest lateral section,"  # 头部中心位置
    f" {1e3 * (HEAD_LOCAL[2] - allv[:, 2].min()):.1f} mm above the table when upright",  # 直立时头部离桌面高度
    f"  cheek to cheek {1e3 * width_aim:.1f} mm at z {mm(HEAD_LOCAL[2])}; at least {1e3 * width_min:.1f} mm for z +13.8 .. +29.0 mm",  # 脸颊间距
    f"  flat cheek: half-width >= 19 mm for x {mm(flat_aim[0])} .. {mm(flat_aim[1])} mm at z {mm(HEAD_LOCAL[2])},"  # 目标高度处平坦脸颊区间
    f" for x {mm(flat_band[0])} .. {mm(flat_band[1])} mm at every z +16 .. +29",  # 整个高度带上的平坦区间
    f"  front to back at z {mm(HEAD_LOCAL[2])}: x {mm(x_back)} (back of the head) .. {mm(x_face)} mm (face)",  # 头前后缘位置
    f"  beak: x {mm(bk[0, 0])} .. {mm(bk[1, 0])}, z {mm(bk[0, 2])} .. {mm(bk[1, 2])}, |y| <= {1e3 * np.abs(bk[:, 1]).max():.1f} mm",  # 喙的包围范围
    f"  head hull z {mm(hd[0, 2])} .. {mm(hd[1, 2])} mm (neck cut at file Y {NECK_YF:g} = z {mm(NECK_YF * S - com[2])}; top of the head)",  # 头部凸包高度范围
    "  body top under the cheeks: " + ", ".join(f"z {mm(body_top(ya))} at |y| {1e3 * ya:.1f}" for ya in (0.0205, 0.024, 0.028, 0.032)) + " mm",  # 脸颊下方身体顶部高度
    f"  pinch band z {mm(PINCH_BAND_Z[0])} .. {mm(PINCH_BAND_Z[1])} mm, aim {mm(HEAD_LOCAL[2])}; above about +29 mm the head curves inward",  # 夹持高度带
]  # 追加报告列表结束
open(os.path.join(OUT, "IMPORT_REPORT.txt"), "w").write("\n".join(report) + "\n")  # 写出导入报告文件
sha = {f: hashlib.sha256(open(f"{SRC}/{f}", "rb").read()).hexdigest() for f in ("duck.obj", "material.mtl", "material_0.png")}  # 计算源文件 SHA-256 校验值
# 内嵌来源声明文本（含来源、哈希与许可证信息）
attribution = f"""Source: Genesis (github.com/Genesis-Embodied-AI/Genesis), bundled asset genesis/assets/meshes/duck/ (the textured rubber duck:
duck.obj, material.mtl, material_0.png), in the Genesis repo since commit 73f9d2d (2024-12-18); copied from the installed
genesis-world {getattr(gs, '__version__', '?')} package. SHA-256: duck.obj {sha['duck.obj']}
  material.mtl {sha['material.mtl']}
  material_0.png {sha['material_0.png']}
Licence: covered only by the Genesis repository's Apache-2.0 licence; where the model originally came from (author, upstream
licence) is not documented in Genesis.
Generated by scripts/assets/make_duck.py; visual OBJ vertices re-expressed in the duck frame (UVs, faces and texture untouched),
MTL map_Kd renamed to texture_map.png, collision hulls and inertia computed from the mesh.
"""  # 来源声明字符串结束
open(os.path.join(OUT, "ATTRIBUTION.txt"), "w").write(attribution)  # 写出来源声明文件
print("\n".join(report))  # 将导入报告打印到标准输出
