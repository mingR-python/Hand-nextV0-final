#!/usr/bin/env python
# 脚本入口注释：该行 shebang 保持不变，下一行为模块文档字符串

"""Find the asset files the dexsuite PyPI package ships.

Every shipped task and every robot is built once (one process each). The model files Genesis is asked to load and the
files Python opens under dexsuite/models are recorded, then followed through their references (MJCF includes, meshes
and textures, URDF meshes, OBJ materials and texture maps, glTF uris).

    PYOPENGL_PLATFORM=egl python scripts/packaging/trace_assets.py [--jobs 4]

writes scripts/packaging/assets.txt: every file a shipped task or robot loads, and the floor textures. Files under
dexsuite/models that no shipped task or robot loads (the rest of the object library) stay in the
repository.
"""  # 模块文档字符串：追踪 dexsuite PyPI 包实际需要携带的资源文件
from __future__ import annotations  # 启用延迟注解求值，允许前向引用

import argparse  # 导入 argparse：解析命令行参数
import json  # 导入 json：在父进程与 worker 间传递规格与结果
import os  # 导入 os：文件描述符转换
import re  # 导入 re：正则提取注册名与 YAML 键
import subprocess  # 导入 subprocess：为每个规格启动子进程
import sys  # 导入 sys：当前解释器路径与审计钩子
import xml.etree.ElementTree as ET  # 导入 ElementTree 并简写为 ET：解析 MJCF/URDF
from concurrent.futures import ThreadPoolExecutor  # 导入线程池：并行调度子进程
from pathlib import Path  # 导入 Path：路径操作

REPO = Path(__file__).resolve().parents[2]  # 仓库根目录（本文件向上三级）
MODELS = REPO / "dexsuite" / "models"  # 模型资源根目录
OUT = Path(__file__).resolve().parent  # 输出目录（本脚本所在目录）

TRACK1 = ["reach", "lift", "push", "pick_place", "stack"]  # 单臂基础任务列表
BIMANUAL_BASE = ["bimanual_reach", "bimanual_lift", "bimanual_push", "bimanual_pick_place", "bimanual_stack"]  # 双臂基础任务列表
TRACK1_GRIPPERS = ["robotiq", "allegro", "umi"]  # 单臂任务使用的夹爪列表
# tasks whose models stay out of the wheel: the window alone would take it over PyPI's 100 MB file limit; the task runs
# from a clone of the repository（这些任务的模型不进入 wheel：仅窗户就会超过 PyPI 的 100 MB 限制，需从仓库克隆运行）
FROM_SOURCE = {"close_window_spray"}  # 仅从源码运行、不打进 wheel 的任务
# tasks built for one robot are traced with it (the others with Franka + Allegro)（为特定机器人构建的任务用该机器人追踪，其余用 Franka + Allegro）
FLOATING_SHARPA = dict(manipulator="floating", gripper="sharpa")  # 浮动底盘 + Sharpa 手的配置
TASK_ROBOT = {t: FLOATING_SHARPA for t in ("spray_graffiti", "put_bread_toaster", "pick_place_duck", "open_safe", "stow_in_safe",  # 为这些任务指定专用机器人
                                          "pliers_in_jewelry_box", "close_window_spray")}  # 继续列出任务名


def specs() -> list[dict]:  # 生成所有待追踪的 (任务, 机器人) 规格
    """(task, make kwargs) for every shipped task and robot."""  # 文档字符串：每个已发布任务与机器人的构建参数
    s = [dict(task=t, kw=dict(manipulator="franka", gripper=g)) for t in TRACK1 for g in TRACK1_GRIPPERS]  # 单臂任务 × 三种夹爪
    s += [dict(task=t, kw=dict(manipulator=["franka", "franka"], gripper=["allegro_left", "allegro_right"]))  # 双臂任务：两台 Franka
          for t in BIMANUAL_BASE]  # 遍历双臂基础任务
    tasks = sorted({m.group(1) for f in (REPO / "dexsuite/environments").rglob("*.py")  # 扫描环境文件中的注册名
                    for m in re.finditer(r'@register_env\("([a-z0-9_]+)"\)', f.read_text())})  # 提取 @register_env 的任务名
    for t in sorted(set(tasks) - FROM_SOURCE):  # 遍历除仅源码任务外的所有任务
        if t.startswith("bimanual"):  # 若为双臂任务
            s.append(dict(task=t, kw=dict(manipulator=["franka", "franka"], gripper=["allegro_left", "allegro_right"])))  # 使用两台 Franka 与左右 Allegro
        else:  # 否则为单臂任务
            s.append(dict(task=t, kw=dict(TASK_ROBOT.get(t, dict(manipulator="franka", gripper="allegro")))))  # 使用专用机器人或默认 Franka + Allegro
    arms = ["franka", "franka_fr3", "gen3", "kuka", "link6", "lite6", "sawyer", "ur5", "ur10", "z1"]  # 所有机械臂列表
    s += [dict(task="reach", kw=dict(manipulator=a, gripper="robotiq")) for a in arms]  # 每台机械臂配 Robotiq 夹爪跑 reach
    grippers = sorted({m.group(1) for f in (MODELS / "grippers").rglob("*.py")  # 扫描夹爪文件中的注册名
                       for m in re.finditer(r'@register_gripper\("([a-z0-9_]+)"\)', f.read_text())})  # 提取 @register_gripper 的夹爪名
    for arm in ("franka", "floating"):                            # every end-effector each one mounts（每个机械臂可挂载的所有末端执行器）
        adapters = set(_yaml_keys(MODELS / f"manipulators/{arm}/{arm}_adapters.yaml"))  # 读取该臂适配器 YAML 的键
        s += [dict(task="reach", kw=dict(manipulator=arm, gripper=g)) for g in grippers if g in adapters]  # 为可挂载的夹爪生成规格
    integrated = ["franka_with_gripper", "aloha_tactile", "gen3_lite", "so_100", "trossen_vx300s", "trossen_wx250s"]  # 一体化机器人列表
    s += [dict(task="reach", kw=dict(manipulator=r)) for r in integrated]  # 每个一体化机器人跑 reach
    return s  # 返回全部规格


def _yaml_keys(path: Path) -> list[str]:  # 提取 YAML 顶层键
    return [m.group(1) for m in re.finditer(r"^([A-Za-z0-9_]+)\s*:", path.read_text(), re.M)]  # 正则匹配行首键名


# --------------------------------------------------------------------------------------------- worker (one build)
def worker(spec_json: str) -> None:  # 子进程入口：构建一个规格并记录读取的文件
    import genesis as gs  # 延迟导入 Genesis（避免父进程加载）

    seen: set[str] = set()  # 已读取文件的绝对路径集合

    def hook(event, args):  # 审计钩子：记录被打开的文件
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):  # 仅处理 open 事件且参数为路径
            p = os.fsdecode(args[0])  # 将路径参数解码为字符串
            try:  # 尝试解析绝对路径
                rp = str(Path(p).resolve())  # 解析为规范绝对路径
            except (OSError, ValueError):  # 解析失败时
                return  # 忽略
            if rp.startswith(str(MODELS)):  # 仅记录 models 目录下的文件
                seen.add(rp)  # 加入集合

    sys.addaudithook(hook)  # 注册审计钩子
    for name in ("MJCF", "URDF", "Mesh"):  # 包装 Genesis 的三种网格/模型加载器
        cls = getattr(gs.morphs, name)  # 取得对应类
        orig = cls.__init__  # 保存原始构造函数

        def wrapped(self, *a, __orig=orig, **k):  # 包装后的构造函数
            if k.get("file"):  # 若传入文件参数
                seen.add(str(Path(str(k["file"])).resolve()))  # 记录该文件
            return __orig(self, *a, **k)  # 调用原始构造函数

        cls.__init__ = wrapped  # 替换构造函数
    import dexsuite as ds  # 导入 dexsuite

    spec = json.loads(spec_json)  # 解析规格
    err = ""  # 错误信息（默认空）
    try:  # 尝试构建环境
        env = ds.make(spec["task"], cameras=None, **spec["kw"])  # 按任务与机器人参数创建环境
        env.reset(seed=0)  # 重置一次以触发资源加载
    except Exception as e:  # noqa: BLE001  reported, the build of the lists stops on it（捕获所有异常，父进程会记录并中止生成清单）
        err = f"{type(e).__name__}: {e}"[:300]  # 截断错误信息
    print("TRACE " + json.dumps({"err": err, "files": sorted(seen)}), flush=True)  # 以 TRACE 前缀输出结果


# --------------------------------------------------------------------------------------------- reference expansion
def _mjcf_refs(path: Path, meshdir: Path | None = None, texdir: Path | None = None) -> list[Path]:  # 解析 MJCF 引用的网格与贴图
    try:  # 尝试解析 XML
        root = ET.parse(path).getroot()  # 解析并取得根元素
    except (ET.ParseError, OSError):  # 解析失败或文件不存在
        return []  # 返回空列表
    base, out = path.parent, []  # 基准目录与结果列表
    for c in root.iter("compiler"):  # 遍历 compiler 元素
        a = c.get("assetdir")  # 资源目录属性
        if c.get("meshdir") or a:  # 若指定网格目录
            meshdir = base / (c.get("meshdir") or a)  # 解析网格目录
        if c.get("texturedir") or a:  # 若指定贴图目录
            texdir = base / (c.get("texturedir") or a)  # 解析贴图目录
    mdir, tdir = meshdir or base, texdir or base  # 未指定时使用基准目录
    for el in root.iter():  # 遍历所有元素
        if el.tag == "include" and el.get("file"):  # 若为 include
            p = (base / el.get("file")).resolve()  # 解析被包含文件
            out += [p, *_mjcf_refs(p, meshdir, texdir)]  # 递归解析其引用
        elif el.tag in ("mesh", "skin", "hfield") and el.get("file"):  # 若为网格类元素
            out.append((mdir / el.get("file")).resolve())  # 记录网格路径
        elif el.tag == "texture":  # 若为贴图元素
            out += [(tdir / el.get(k)).resolve() for k in ("file", "fileright", "fileleft", "fileup", "filedown",  # 记录各方向贴图文件
                                                            "filefront", "fileback") if el.get(k)]  # 仅处理已设置的属性
    return out  # 返回引用列表


def _urdf_refs(path: Path) -> list[Path]:  # 解析 URDF 引用的网格
    try:  # 尝试解析 XML
        root = ET.parse(path).getroot()  # 解析并取得根元素
    except (ET.ParseError, OSError):  # 解析失败或文件不存在
        return []  # 返回空列表
    out = []  # 结果列表
    for m in root.iter("mesh"):  # 遍历 mesh 元素
        f = re.sub(r"^package://[^/]+/", "", m.get("filename") or "")  # 去掉 package:// 前缀
        if f:  # 若路径非空
            cands = [path.parent / f, path.parent.parent / f]  # 候选路径：同目录与上级目录
            out.append(next((c for c in cands if c.exists()), cands[0]).resolve())  # 取第一个存在的候选
    return out  # 返回引用列表


def _obj_refs(path: Path) -> list[Path]:  # 解析 OBJ 引用的材质与贴图
    out = []  # 结果列表
    try:  # 尝试读取文件
        lines = path.read_text(errors="ignore").splitlines()[:5000]  # 读取前 5000 行
    except OSError:  # 读取失败
        return out  # 返回空列表
    for line in lines:  # 遍历行
        if line.startswith("mtllib"):  # 若为材质库引用
            mtl = (path.parent / line.split(None, 1)[1].strip()).resolve()  # 解析材质文件路径
            out.append(mtl)  # 记录材质文件
            if mtl.exists():  # 若材质文件存在
                for ml in mtl.read_text(errors="ignore").splitlines():  # 逐行读取材质
                    parts = ml.strip().split()  # 拆分字段
                    if parts and parts[0].lower() in ("map_kd", "map_ks", "map_ka", "map_bump", "bump", "map_d", "norm",  # 若为贴图映射指令
                                                      "map_ns", "disp", "map_pr", "map_pm"):  # 继续列出支持的贴图指令
                        out.append((mtl.parent / parts[-1]).resolve())  # 记录贴图路径
    return out  # 返回引用列表


def _gltf_refs(path: Path) -> list[Path]:  # 解析 glTF 的 buffers 与 images 引用
    try:  # 尝试读取并解析 JSON
        d = json.loads(path.read_text())  # 解析 glTF JSON
    except (OSError, ValueError):  # 读取或解析失败
        return []  # 返回空列表
    return [(path.parent / x["uri"]).resolve() for k in ("buffers", "images") for x in d.get(k, [])  # 解析每个 uri 引用
            if "uri" in x and not x["uri"].startswith("data:")]  # 跳过内嵌 data: URI


def expand(files: set[Path]) -> set[Path]:  # 递归展开所有文件引用
    todo, used = list(files), set()  # 待处理队列与已处理集合
    while todo:  # 队列非空时循环
        p = todo.pop()  # 取出一个路径
        if p in used or not str(p).startswith(str(MODELS)):  # 已处理或不在模型目录则跳过
            continue  # 跳过
        used.add(p)  # 标记已处理
        s = p.suffix.lower()  # 文件扩展名
        refs = {".xml": _mjcf_refs, ".urdf": _urdf_refs, ".obj": _obj_refs, ".gltf": _gltf_refs}.get(s, lambda _: [])(p)  # 按扩展名选择解析器
        todo += [r for r in refs if r not in used]  # 将新引用加入队列
    return {p for p in used if p.is_file()}  # 返回实际存在的文件集合


def main() -> None:  # 主函数：并行构建、汇总引用并写出 assets.txt
    ap = argparse.ArgumentParser()  # 创建参数解析器
    ap.add_argument("--jobs", type=int, default=4)  # 并行任务数（默认 4）
    ap.add_argument("--worker")  # 内部参数：以 worker 模式运行
    a = ap.parse_args()  # 解析参数
    if a.worker:  # 若为 worker 模式
        worker(a.worker)  # 运行 worker 并返回
        return  # 结束
    all_specs = specs()  # 生成全部规格

    def run(spec):  # 启动子进程执行一个规格
        r = subprocess.run([sys.executable, __file__, "--worker", json.dumps(spec)], capture_output=True, text=True,  # 以子进程运行本文件
                           cwd="/tmp", timeout=1800)  # 工作目录 /tmp，超时 30 分钟
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("TRACE ")), None)  # 找到 TRACE 输出行
        d = json.loads(line[6:]) if line else {"err": (r.stderr or r.stdout)[-300:], "files": []}  # 解析结果，无输出则记录错误
        print(("FAILED " if d["err"] else "ok     ") + spec["task"], spec["kw"], d["err"][:120], flush=True)  # 打印进度
        return spec, d  # 返回规格与结果

    with ThreadPoolExecutor(a.jobs) as pool:  # 创建线程池
        results = list(pool.map(run, all_specs))  # 并行执行全部规格
    failed = [(s, d["err"]) for s, d in results if d["err"]]  # 收集失败项
    if failed:  # 若有失败
        raise SystemExit(f"{len(failed)} builds failed, lists not written")  # 中止且不写清单
    used = expand({Path(f) for _, d in results for f in d["files"]})  # 展开所有读取文件及其引用
    textures = {p.resolve() for p in (MODELS / "textures").rglob("*") if p.is_file()}   # selectable floors（可选地面贴图）
    config = (".py", ".pyc", ".yaml", ".yml")                     # code and configs ship as package data（代码与配置作为包数据携带）
    assets = {p for p in used | textures if p.suffix not in config}  # 去掉代码与配置后的资源集合
    (OUT / "assets.txt").write_text("\n".join(sorted(str(p.relative_to(MODELS.resolve())) for p in assets)) + "\n")  # 写出相对路径清单
    print(f"{len(assets)} files {sum(p.stat().st_size for p in assets) / 1e6:.1f} MB")  # 打印文件数与总大小

if __name__ == "__main__":  # 作为脚本直接运行时
    main()  # 执行主函数
