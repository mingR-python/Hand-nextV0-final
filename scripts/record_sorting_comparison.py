"""从 Genesis 独立相机原生录制 BC-T 与 ACT 的同场景操作。"""
# 模块级中文释义：从 Genesis 独立相机原生录制 BC-T 与 ACT 的同场景操作。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import json  # JSON 序列化
import subprocess  # 子进程（调用 ffmpeg）
from pathlib import Path  # 路径操作
from unittest.mock import patch  # 打补丁替换相机创建

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算
from PIL import Image, ImageDraw, ImageFont  # 图像处理、绘图与字体

import dexsuite as ds  # DexSuite 顶层 API
from dexsuite.core.camera import CameraSystem  # 相机系统类
from scripts import train_sorting_act as act  # 导入 ACT 训练脚本为 act
from scripts.sorting_demo import make_sorting_cameras  # 排序场景相机配置
from scripts import train_sorting_bc_t as comparison  # 导入 BC-T 脚本为 comparison

WIDTH, HEIGHT, FPS = 1920, 1080, 20  # 录制分辨率与帧率
DEFAULT_FONT = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "NotoSansSC-VF.ttf"  # 内置开源中文字体（Noto Sans SC，SIL OFL 1.1）
CLASS_NAMES = ("Cube", "Sphere", "Cylinder")  # 英文类别名


def load_font(font_path, size):  # 加载中文字体，字体缺失时回退到 Pillow 默认字体
    """加载指定中文字体；缺失时使用内置 Noto Sans SC，仍失败则回退默认字体。"""
    path = Path(font_path)  # 统一转为 Path
    if not path.is_file():  # 指定字体不存在
        path = DEFAULT_FONT  # 使用内置字体
    try:  # 优先加载内置/指定字体
        font = ImageFont.truetype(str(path), size)  # 加载 TrueType/OpenType 字体
        try:  # 可变字体设置常规字重
            font.set_variation_by_name("Regular")  # 设置为 Regular 字重
        except (AttributeError, OSError, ValueError):  # 静态字体或不支持变体
            pass  # 忽略变体设置失败
        return font  # 返回加载成功的字体
    except OSError:  # 字体文件仍不可用
        try:  # 回退到 Pillow 默认字体
            return ImageFont.load_default(size=size)  # 使用带字号的默认字体
        except TypeError:  # 旧版 Pillow 不支持 size 参数
            return ImageFont.load_default()  # 使用无字号默认字体


def video_examples(report):
    """优先录可完整比较三类的同一场景，必要时逐类选配对场景。"""
    seeds = report["seeds"]  # 场景种子列表
    outcomes = {(r["seed"], r["class_id"], r["method"]): r["success"] for r in report["episodes"]}  # 三元组成交结果
    if len(outcomes) != len(seeds) * len(CLASS_NAMES) * len(comparison.METHODS):  # 结果不完整
        raise ValueError("录像需要完整的配对评估结果。")  # 报错
    successes = {  # 每种子每类的成功方法数
        (seed, class_id): sum(outcomes[seed, class_id, name] for name in comparison.METHODS)  # 统计成功方法数
        for seed in seeds for class_id in range(len(CLASS_NAMES))  # 遍历种子与类别
    }
    shared = next((seed for seed in seeds if all(  # 找三类全部成功的同一种子
        successes[seed, i] == len(comparison.METHODS) for i in range(len(CLASS_NAMES))  # 三类均全成功
    )), None)  # 无则 None
    return [shared if shared is not None else max(seeds, key=lambda seed: successes[seed, i])  # 逐类选最优种子
            for i in range(len(CLASS_NAMES))]  # 返回各类种子列表


def make_recording_env(device, *, task="sorting_demo"):
    original_create = CameraSystem.create  # 保存原始 create 方法
    capture_camera = None  # 录制相机句柄
    wrist_camera = None  # 腕部跟随相机句柄

    def create_with_recording_camera(system):
        nonlocal capture_camera, wrist_camera  # 声明修改外层变量
        original_create(system)  # 先调用原始创建逻辑
        # 直接挂到场景里，保持感知系统只读取原来的 RGB-D 相机。
        capture_camera = system.scene.add_camera(  # 在场景中新增录制相机
            res=(WIDTH, HEIGHT), pos=(0.95, 0, 1.10), lookat=(0.35, 0, 0), fov=47, GUI=False,  # 分辨率、位姿、视场角
        )
        wrist_camera = system.scene.add_camera(  # 机器人视角：每帧跟随末端
            res=(640, 360), pos=(0.45, 0, 0.75), lookat=(0.4, 0, 0), fov=65, GUI=False,
        )

    with patch.object(CameraSystem, "create", create_with_recording_camera):  # 替换 create 方法
        env = act.make_env(device=device, task=task)  # 创建环境（默认静态相机）
    env.wrist_record_camera = wrist_camera  # 暴露给录像器
    return env, capture_camera  # 返回环境与录制相机


def record(args):
    torch.set_num_threads(2)  # 限制线程数
    report = json.loads(args.comparison.read_text(encoding="utf-8"))  # 读取配对评估报告
    hashes = {"BC-T": comparison.file_hash(args.bc_t), "ACT": comparison.file_hash(args.act)}  # 权重哈希
    if hashes != report["checkpoint_hashes"]:  # 权重与报告不一致
        raise ValueError("录像权重与配对评估使用的权重不一致。")  # 报错
    seeds = video_examples(report)  # 选择录像场景
    args.output.mkdir(parents=True, exist_ok=False)  # 创建输出目录
    tmp = args.output / ".recording.tmp.mp4"  # 临时视频路径
    video = args.output / "bc-t-act-1080p.mp4"  # 最终视频路径
    font_path = args.font or DEFAULT_FONT  # 字体路径
    if args.font is not None and not Path(font_path).is_file():  # 显式指定字体但不存在
        raise FileNotFoundError(font_path)  # 报错
    chinese = Path(font_path).is_file() or DEFAULT_FONT.is_file()  # 内置或指定中文字体是否存在
    font = load_font(font_path, 40)  # 加载字体（缺失时回退默认字体）
    env, camera = make_recording_env(args.device)  # 创建录制环境
    try:  # 录制流程
        sensor = env.camera_sys.get_camera(act.CAMERA_NAME)  # 获取感知相机
        models = comparison.load_models(args, env.device)  # 加载模型
        runs = []  # 录制记录列表
        cmd = [  # ffmpeg 编码命令
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",  # 输入参数
            "-pix_fmt", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),  # 原始视频格式
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",  # 从管道读入并编码
            "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),  # 输出参数与路径
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:  # 启动 ffmpeg 子进程
            frames = 0  # 帧计数器
            for class_id, seed in enumerate(seeds):  # 逐类逐场景
                name_cn = act.CLASSES[class_id].label  # 中文类别名
                label = name_cn if chinese else CLASS_NAMES[class_id]  # 选中文或英文标签
                for name in comparison.METHODS:  # 逐方法录制
                    title = f"{name}   |   {label}   |   {seed}"  # 标题文本
                    start = frames  # 记录起始帧

                    def capture():
                        nonlocal frames  # 声明修改外层帧计数
                        rendered = camera.render(rgb=True, depth=False)[0]  # 渲染录制相机彩色帧
                        if isinstance(rendered, torch.Tensor):  # 张量则转 NumPy
                            rendered = rendered.cpu().numpy()
                        if rendered.shape != (HEIGHT, WIDTH, 3) or rendered.dtype != np.uint8:  # 帧格式异常
                            raise ValueError(f"录制相机帧格式无效：{rendered.shape} {rendered.dtype}")  # 报错
                        image = Image.fromarray(rendered)  # 转 PIL 图像
                        draw = ImageDraw.Draw(image)  # 创建绘图对象
                        box = draw.textbbox((44, 30), title, font=font, anchor="lt")  # 计算标题文本框
                        draw.rounded_rectangle((24, 14, box[2] + 20, box[3] + 18), radius=10, fill=(20, 24, 27))  # 画背景框
                        draw.text((44, 30), title, font=font, fill="white", anchor="lt")  # 写标题
                        encoder.stdin.write(image.tobytes())  # 写入编码器
                        frames += 1  # 帧计数加一

                    prediction = comparison.predict_episode(name, *models[name], class_id, env.device)  # 预测轨迹
                    result = act.evaluate_episode(env, sensor, prediction, seed, class_id, capture=capture)  # 执行并录制
                    runs.append({"method": name, "seed": seed, "class_id": class_id, "class": name_cn,  # 组装记录
                                 "first_frame": start, "frames": frames - start, "success": result["success"],  # 起止帧与成功
                                 "final_hold_steps": result.get("final_hold_steps", 0)})  # 最终保持步数
                    print(runs[-1], flush=True)  # 打印本条记录
            encoder.stdin.close()  # 关闭编码器输入流
            if encoder.wait() != 0:  # 编码失败
                raise RuntimeError("高清录像编码失败。")  # 报错
        tmp.replace(video)  # 替换为正式视频
        act.write_json(args.output / "capture.json", {  # 写录制元数据
            "video": video.name, "native_resolution": [WIDTH, HEIGHT], "fps": FPS, "frames": frames,  # 视频名、分辨率、帧率、帧数
            "sensor_resolution": list(sensor.res), "device": str(env.device),  # 感知相机分辨率与设备
            "checkpoint_hashes": hashes, "episodes": runs,  # 权重哈希与录制记录
        })
    finally:  # 无论成功失败
        env.close()  # 关闭环境


def main():
    parser = argparse.ArgumentParser(description=__doc__)  # 参数解析器
    comparison.checkpoint_arguments(parser)  # 复用权重参数
    parser.add_argument("--comparison", type=Path, required=True)  # 配对评估报告路径
    parser.add_argument("--font", type=Path)  # 字体路径
    record(parser.parse_args())  # 执行录制


if __name__ == "__main__":  # 作为主程序执行
    main()  # 调用主函数
