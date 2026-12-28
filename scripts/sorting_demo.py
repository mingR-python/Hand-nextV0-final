"""渲染多物体场景，识别三维信息并运行策略网络前向。"""
# 模块级中文释义：渲染多物体场景，识别三维信息并运行策略网络前向。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import json  # JSON 序列化
from dataclasses import asdict  # 数据类转字典
from itertools import permutations  # 排列组合
from pathlib import Path  # 路径操作

import cv2  # OpenCV 图像处理
import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算
from PIL import Image  # 图像处理库

import dexsuite as ds  # DexSuite 仿真框架
from dexsuite.environments.single.sorting.layout import (  # 导入布局模块
    BASE_CLEARANCE,  # 基座净空半径
    CLASSES,  # 物体类别定义
    INSTANCES_PER_CLASS,  # 每类实例数
    OBJECTS,  # 展平物体规格序列
    SPAWN_GAP,  # 最小间隙
    TARGET_HALF_SIZE,  # 放置区半边长
)
from dexsuite.environments.single.sorting.perception import perceive  # 视觉感知函数
from dexsuite.environments.single.sorting.policy_input import make_demo_policy, pack_policy_input  # 演示策略与输入打包

CAMERA_NAME = "sorting"  # 相机名
MAX_ERROR_M = 0.02  # 允许的最大定位误差（米）


def _verify_frame(env, objects, targets):
    """对已渲染的一帧检查物体分布和三维定位误差。"""
    actual_objects, actual_targets = env.reference_positions()  # 读取仿真真值物体与放置区位置
    area = env.sampling_area  # 采样区域
    for index, (xyz, spec) in enumerate(zip(actual_objects, OBJECTS)):  # 逐件检查物体
        xy = xyz[:2]  # 取水平坐标
        footprint = spec.footprint  # 占地半径
        if not area.contains(xy, footprint) or not env.is_reachable(*xy):  # 越界或不可达
            raise RuntimeError(f"物体 {index + 1} 超出可达采样区。")  # 报错
        if np.linalg.norm(xy - area.center) < BASE_CLEARANCE + footprint:  # 离基座过近
            raise RuntimeError(f"物体 {index + 1} 距基座过近。")  # 报错
        target_deltas = np.maximum(np.abs(actual_targets[:, :2] - xy) - TARGET_HALF_SIZE, 0)  # 与各放置区越界量
        if np.linalg.norm(target_deltas, axis=1).min() < footprint + SPAWN_GAP - 1e-5:  # 离放置区过近
            raise RuntimeError(f"物体 {index + 1} 距放置区过近。")  # 报错
        for previous in range(index):  # 与已检查物体两两比较
            clearance = footprint + OBJECTS[previous].footprint + SPAWN_GAP - 1e-5  # 最小间距
            if np.linalg.norm(xy - actual_objects[previous, :2]) < clearance:  # 间距不足
                raise RuntimeError(f"物体 {index + 1} 与物体 {previous + 1} 间距不足。")  # 报错

    errors = []  # 物体定位误差列表
    for class_id, spec in enumerate(CLASSES):  # 逐类校验
        detected = [item.position_m for item in objects if item.class_id == class_id]  # 该类检测位置
        if len(detected) != INSTANCES_PER_CLASS or any(xyz is None for xyz in detected):  # 数量或位置异常
            raise RuntimeError(f"{spec.label}的有效识别数量不符合预期。")  # 报错
        first = class_id * INSTANCES_PER_CLASS  # 该类在真值中的起始索引
        truth = actual_objects[first:first + INSTANCES_PER_CLASS]  # 该类真值位置
        # 同类实例按最小总误差一对一匹配，检测模块本身无需知道仿真实体编号。
        candidates = (np.linalg.norm(truth - predicted, axis=1) for predicted in permutations(detected))  # 枚举匹配的误差
        errors.extend(min(candidates, key=np.sum).tolist())  # 取最小总误差匹配并追加

    if len(targets) != len(CLASSES) or any(item.position_m is None for item in targets):  # 放置区识别异常
        raise RuntimeError("放置区的有效识别数量不符合预期。")  # 报错
    target_errors = [float(np.linalg.norm(item.position_m - actual_targets[item.class_id])) for item in targets]  # 放置区误差
    if max(errors + target_errors) > MAX_ERROR_M:  # 误差超阈值
        raise RuntimeError(f"定位误差超过阈值 {MAX_ERROR_M:.2f} 米。")  # 报错
    return {  # 返回校验结果
        "object_errors_m": errors,  # 物体误差列表
        "target_errors_m": target_errors,  # 放置区误差列表
        "reference_objects_m": actual_objects.tolist(),  # 真值物体位置
        "reference_targets_m": actual_targets.tolist(),  # 真值放置区位置
    }


def _annotate(rgb, objects, targets):
    """在原始仿真帧上标出检测框和类别对应关系。"""
    scale = 3  # 放大倍数
    rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)  # 最近邻放大
    counters = [0] * len(CLASSES)  # 各类计数
    for item in sorted(objects, key=lambda item: item.bbox_px[:2]):  # 按检测框左上角排序
        counters[item.class_id] += 1  # 该类计数加一
        _draw_detection(rgb, item, f"{item.class_id + 1}-{counters[item.class_id]}", scale)  # 画物体检测框
    for item in targets:  # 遍历放置区
        _draw_detection(rgb, item, f"T{item.class_id + 1}", scale)  # 画放置区检测框
    return rgb  # 返回标注后的图像


def _draw_detection(image, item, label, scale):
    x, y, width, height = (value * scale for value in item.bbox_px)  # 缩放检测框坐标
    color = (255, 255, 255) if item.position_m is not None else (255, 175, 55)  # 有位置用白色，否则橙色
    cv2.rectangle(image, (x, y), (x + width, y + height), (15, 15, 15), 3)  # 画深色外框
    cv2.rectangle(image, (x, y), (x + width, y + height), color, 1)  # 画彩色内框
    anchor = (x, max(14, y - 5))  # 文本锚点
    for thickness, ink in ((4, (15, 15, 15)), (1, color)):  # 先描深色边再写彩色字
        cv2.putText(image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, thickness, cv2.LINE_AA)  # 写标签


def _write_json(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")  # 写 JSON


def make_sorting_cameras(*, overhead=False):
    """按任务选择正俯视或单件抓取基线的静态 RGB-D 相机。"""
    if overhead:  # 俯视相机（用于完整场景）
        camera = ds.StaticCamOptions(  # 静态相机选项
            pos=(0.49, 0.0, 1.25), lookat=(0.49, 0.0, 0.0), up=(-1.0, 0.0, 0.0),  # 位置、朝向、上方向
            fov=53, res=(384, 384),  # 视场角与分辨率
        )
    else:  # 斜视相机（单件抓取基线）
        camera = ds.StaticCamOptions(  # 静态相机选项
            pos=(0.95, 0, 1.10), lookat=(0.35, 0, 0), fov=49, res=(224, 224),  # 位置、朝向、视场角与分辨率
        )
    return ds.CamerasOptions(  # 返回相机集合选项
        static={CAMERA_NAME: camera},  # 静态相机
        dynamic={},  # 无动态相机
        modalities=("rgb", "depth"),  # 输出彩色与深度
    )


def run(seed: int, count: int, output_dir: Path, *, verify: bool) -> None:
    """重置场景、运行检测和前向，并保存本地验收证据。"""
    ds.set_device("cuda")  # 设置 CUDA 设备
    env = ds.make(  # 创建仿真环境
        "sorting_demo", manipulator="franka", gripper="allegro", n_envs=1,  # 任务、机械臂、夹爪、单环境
        cameras=make_sorting_cameras(), render_mode="rgb_array",  # 相机与渲染模式
    )
    try:  # 运行流程
        output_dir.mkdir(parents=True, exist_ok=True)  # 创建输出目录
        camera = env.camera_sys.get_camera(CAMERA_NAME)  # 获取相机
        intrinsics, extrinsics = camera.intrinsics, camera.extrinsics  # 读取内外参
        torch.manual_seed(0)  # 固定随机种子
        policy = make_demo_policy(env.action_space.shape[0]).to(env.device).eval()  # 构建演示策略
        summary = {  # 组装摘要字典
            "seed_count": count,  # 种子数量
            "class_mapping": {str(i): spec.label for i, spec in enumerate(CLASSES)},  # 类别映射
            "device": torch.cuda.get_device_name(env.device),  # 设备名
            "camera_resolution": list(camera.res),  # 相机分辨率
            "policy_parameters": sum(param.numel() for param in policy.parameters()),  # 策略参数量
            "workspace": asdict(env.sampling_area),  # 工作区信息
            "table_z_m": env.table_z,  # 桌面高度
            "approach_z_m": env.approach_z,  # 接近高度
            "frames": [],  # 帧列表
        }
        layouts = []  # 布局列表
        for current_seed in range(seed, seed + count):  # 遍历种子
            obs, _ = env.reset(seed=current_seed)  # 重置环境
            frames = obs["cameras"][CAMERA_NAME]  # 取相机帧
            rgb = frames["rgb"].cpu().numpy()  # 彩色帧
            depth = frames["depth"].cpu().numpy()  # 深度帧
            objects, targets = perceive(  # 视觉感知
                rgb, depth, intrinsics, extrinsics, near=camera.near, far=camera.far,  # 输入与相机参数
            )
            features = pack_policy_input(objects, targets, device=env.device)  # 打包策略输入
            with torch.inference_mode():  # 推理模式
                action = policy(features)  # 策略前向
            if action.shape != (1, env.action_space.shape[0]) or not torch.isfinite(action).all():  # 输出异常
                raise RuntimeError("策略网络前向输出的形状或数值无效。")  # 报错

            result = {  # 组装结果字典
                "seed": current_seed,  # 种子
                "coordinate_frame": "仿真世界坐标系，单位为米",  # 坐标系说明
                "objects": [asdict(item) for item in objects],  # 物体检测结果
                "targets": [asdict(item) for item in targets],  # 放置区检测结果
                "policy_input_dtype": str(features.dtype),  # 输入数据类型
                "policy_input_shape": list(features.shape),  # 输入形状
                "policy_input": features[0].tolist(),  # 输入数值
                "policy_output_shape": list(action.shape),  # 输出形状
                "policy_output": action[0].tolist(),  # 输出数值
            }
            if verify:  # 若需校验
                result["verification"] = _verify_frame(env, objects, targets)  # 校验帧
                layouts.append(result["verification"]["reference_objects_m"])  # 记录布局

            destination = output_dir / f"seed-{current_seed:02d}"  # 单种子子目录
            destination.mkdir(exist_ok=True)  # 创建子目录
            Image.fromarray(rgb).save(destination / "scene.png")  # 保存原始场景图
            Image.fromarray(_annotate(rgb, objects, targets)).save(destination / "annotated.png")  # 保存标注图
            _write_json(destination / "observations.json", result)  # 写观测 JSON
            summary["frames"].append(str(destination.relative_to(output_dir)))  # 记录帧目录
            print(f"种子 {current_seed}：{len(objects)} 件物体，{len(targets)} 个放置区，前向输出 {list(action.shape)}")  # 打印进度

        if verify:  # 若需校验
            env.reset(seed=seed)  # 复跑首个种子
            repeated, _ = env.reference_positions()  # 读取复跑布局
            if not np.allclose(repeated, layouts[0], atol=1e-6, rtol=0):  # 复跑布局不一致
                raise RuntimeError("种子复跑的布局不同。")  # 报错
            if len({tuple(np.asarray(layout).flatten()) for layout in layouts}) != count:  # 布局有重复
                raise RuntimeError("不同种子生成了重复的布局。")  # 报错
            summary["seed_reproducibility_verified"] = True  # 标记可复现性已验证
        _write_json(output_dir / "summary.json", summary)  # 写摘要
        print(f"仿真证据已保存至 {output_dir}")  # 打印完成
    finally:  # 无论成功失败
        env.close()  # 关闭环境


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)  # 参数解析器
    parser.add_argument("--seed", type=int, default=0, help="第一个布局的随机种子")  # 起始种子参数
    parser.add_argument("--count", type=int, default=1, help="连续随机种子的数量")  # 种子数量参数
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sorting_demo"), help="保存仿真证据的本地目录")  # 输出目录参数
    parser.add_argument("--verify", action="store_true", help="检查布局、定位误差和种子可复现性")  # 校验开关
    args = parser.parse_args()  # 解析参数
    if args.seed < 0 or args.count < 1:  # 参数合法性校验
        parser.error("随机种子应为非负整数，数量应为正整数。")  # 非法则报错
    if not torch.cuda.is_available():  # 未检测到 CUDA
        parser.error("未检测到 CUDA。请按复现指南检查本机显卡和 WSL 环境。")  # 报错
    run(args.seed, args.count, args.output_dir, verify=args.verify)  # 运行


if __name__ == "__main__":  # 作为主程序执行
    main()  # 调用主函数
