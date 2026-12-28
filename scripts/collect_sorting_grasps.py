"""从三类别桌面场景采集可以训练的视觉抓取示范。"""
# 模块级中文释义：从三类别桌面场景采集可训练的视觉抓取示范。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import json  # JSON 序列化
from collections import Counter  # 计数容器
from dataclasses import asdict, dataclass, field  # 数据类辅助函数
from pathlib import Path  # 路径操作

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算
from PIL import Image  # 图像处理库

import dexsuite as ds  # DexSuite 仿真框架
from dexsuite.environments.single.sorting.grasp_data import (  # 导入示范数据模块
    ACTION_SIZE,  # 动作维度
    OBSERVATION_SIZE,  # 观测维度
    SCHEMA_VERSION,  # 示范文件格式版本号
    make_grasp_policy,  # 构建抓取策略网络的函数
    policy_observation,  # 拼接策略观测的函数
    save_episode,  # 保存示范的函数
)
from dexsuite.environments.single.sorting.grasp_expert import (  # 导入抓取专家模块
    HOLD_STEPS,  # 保持步数阈值
    LIFT_HEIGHT_M,  # 抬升高度阈值（米）
    PHASES,  # 阶段定义
    GraspExpert,  # 抓取专家类
    GraspProfile,  # 抓取配置数据类
    grasp_contacts,  # 计算接触位的函数
    joint_names,  # 关节名列表函数
    longest_stable_hold,  # 最长稳定保持长度函数
    match_reference,  # 关联验收实体函数
    rank_detections,  # 检测排序函数
)
from dexsuite.environments.single.sorting.layout import CLASSES  # 物体类别定义
from dexsuite.environments.single.sorting.perception import perceive, perceive_shape_shade  # 视觉感知函数（含形状+深浅模式）
from scripts.sorting_demo import CAMERA_NAME, make_sorting_cameras  # 相机名与相机构建函数

ROUND_PROFILE = GraspProfile(dz=-0.008, side_support=True, lift=0.068)  # 球体/圆柱的专用抓取配置：下探 0.008 米、侧面支撑、抬升 0.068 米
PROFILES = (GraspProfile(), ROUND_PROFILE, ROUND_PROFILE)  # 三类物体的抓取配置（立方体用默认，其余用圆角配置）


@dataclass  # 数据类装饰器
class Trace:  # 定义单回合示范轨迹容器
    """同一回合的步前观测、专家指令和步后物理证据。"""

    observations: list[np.ndarray] = field(default_factory=list)  # 步前观测列表
    actions: list[np.ndarray] = field(default_factory=list)  # 专家动作列表
    lift: list[float] = field(default_factory=list)  # 抬升高度列表
    contacts: list[int] = field(default_factory=list)  # 接触位掩码列表
    positions: list[np.ndarray] = field(default_factory=list)  # 步后物体位置列表
    previews: list[Image.Image] = field(default_factory=list)  # 预览帧列表


def _detect(obs, camera, *, shape_color=False, table_z=None):
    frames = obs["cameras"][CAMERA_NAME]  # 取出指定相机的帧
    rgb = frames["rgb"].cpu().numpy()  # 彩色帧转 NumPy 数组
    kwargs = {"near": camera.near, "far": camera.far}  # 基础相机参数
    if shape_color:  # 形状+深浅感知
        detections = perceive_shape_shade(  # 调用形状+深浅感知
            rgb, frames["depth"].cpu().numpy(), camera.intrinsics, camera.extrinsics,  # 传入彩色、深度、内参、外参
            table_z=table_z, **kwargs,  # 传入桌高用于高度过滤
        )
    else:  # 旧感知
        detections = perceive(  # 调用原感知
            rgb, frames["depth"].cpu().numpy(), camera.intrinsics, camera.extrinsics, **kwargs,  # 传入参数
        )
    return rgb, detections  # 返回彩色帧与检测结果


def _attempt(env, camera, policy, *, seed, class_id, preview):
    obs, _ = env.reset(seed=seed)  # 用指定种子重置环境
    _, (objects, _) = _detect(obs, camera)  # 检测开局物体
    candidates = rank_detections(objects, class_id)  # 按类别排序检测候选
    if not candidates:  # 若没有候选
        return None, {"reason": "视觉未检测到有效的目标实例"}  # 返回失败与原因

    expert = GraspExpert(env, obs)  # 创建抓取专家
    for selected in candidates:  # 逐个候选尝试
        plan = expert.plan(selected, PROFILES[class_id])  # 规划接近轨迹
        if plan is not None:  # 若规划成功
            break  # 跳出循环
    else:  # 所有候选都失败
        return None, {"reason": "同类目标的接近轨迹未通过逆运动学"}  # 返回失败与原因

    reference = match_reference(env, selected)  # 关联视觉目标到仿真验收实体
    if reference is None:  # 若无法关联
        return None, {"reason": "视觉目标未能关联到验收实体"}  # 返回失败与原因
    z0 = reference.get_pos()[2].item()  # 记录初始高度（米）
    trace = Trace()  # 创建轨迹容器
    for index, step in enumerate(plan):  # 逐规划步执行
        rgb, (objects, targets) = _detect(obs, camera)  # 重新检测当前帧
        state = obs["state"]  # 读取机器人状态
        features = policy_observation(  # 组装策略观测
            objects, targets, state["manipulator"]["qpos"], state["gripper"]["qpos"],  # 视觉、臂关节、手关节
            selected, step.phase, step.progress,  # 选中物体、阶段、进度
        )
        with torch.inference_mode():  # 推理模式（无梯度）
            prediction = policy(features.unsqueeze(0).to(env.device))  # 策略前向
        if prediction.shape != (1, ACTION_SIZE) or not torch.isfinite(prediction).all():  # 输出形状或数值异常
            raise RuntimeError("采集观测的策略前向输出无效。")  # 报错
        if preview and index % 4 == 0:  # 若需预览且每 4 步
            trace.previews.append(Image.fromarray(rgb))  # 保存预览帧

        trace.observations.append(features.numpy())  # 记录观测
        trace.actions.append(step.action.cpu().numpy())  # 记录专家动作
        obs, _, terminated, truncated, _ = env.step(step.action)  # 执行一步环境
        if terminated.item() or truncated.item():  # 若回合提前结束
            return None, {"reason": "仿真回合提前结束"}  # 返回失败与原因
        position = reference.get_pos().cpu().numpy()  # 读取物体当前位置
        trace.positions.append(position)  # 记录位置
        trace.lift.append(float(position[2] - z0))  # 记录相对抬升高度
        trace.contacts.append(grasp_contacts(env.robot.hand_ent, reference))  # 记录接触位

    hold = longest_stable_hold(trace.lift[-HOLD_STEPS:], trace.contacts[-HOLD_STEPS:])  # 计算末段稳定保持步数
    result = {  # 组装结果字典
        "selected_position_m": list(selected.position_m),  # 选中物体位置
        "initial_height_m": z0,  # 初始高度
        "peak_lift_m": max(trace.lift),  # 峰值抬升
        "final_lift_m": trace.lift[-1],  # 最终抬升
        "hold_steps": hold,  # 保持步数
        "steps": len(plan),  # 总步数
    }
    if hold != HOLD_STEPS:  # 若保持步数未达标
        result["reason"] = "末段双指接触或抬升高度未达到判据"  # 记录失败原因
        return None, result  # 返回失败与结果
    if preview:  # 若需预览
        final_rgb = obs["cameras"][CAMERA_NAME]["rgb"].cpu().numpy()  # 读取最终帧
        trace.previews.extend([Image.fromarray(final_rgb)] * 4)  # 追加 4 帧最终画面
    return trace, result  # 返回轨迹与结果


def _write_manifest(output, manifest):
    temp = output / ".manifest.tmp"  # 临时清单路径
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")  # 写临时 JSON
    temp.replace(output / "manifest.json")  # 原子替换到正式路径


def run(output: Path, per_class: int, max_seeds: int, start_seed: int) -> bool:
    """顺序采集，每个随机种子使用一个仿真环境。"""
    output.mkdir(parents=True, exist_ok=True)  # 创建输出目录
    if any(output.iterdir()):  # 若输出目录非空
        raise ValueError("输出目录已有文件，请为这批示范指定一个空目录。")  # 报错
    ds.set_device("cuda")  # 设置 CUDA 设备
    control = ds.ControllerOptions("joint_position", {"normalized": False, "clip": True})  # 关节位置控制器选项
    robot = ds.RobotOptions(single=ds.ArmOptions(  # 单臂机器人选项
        manipulator="franka", gripper="allegro",  # Franka 臂 + Allegro 手
        manipulator_controller=control, gripper_controller=control,  # 臂和手都用同一关节控制器
    ))
    env = ds.make(  # 创建仿真环境
        "sorting_demo", robot=robot, n_envs=1, control_hz=20,  # 任务名、机器人、单环境、20Hz
        cameras=make_sorting_cameras(), render_mode="rgb_array",  # 相机与渲染模式
    )
    try:  # 采集流程
        camera = env.camera_sys.get_camera(CAMERA_NAME)  # 获取相机
        torch.manual_seed(0)  # 固定随机种子
        policy = make_grasp_policy().to(env.device).eval()  # 构建并切换到评估模式的策略网络
        counts = Counter()  # 各类成功计数
        manifest = {  # 组装清单字典
            "schema_version": SCHEMA_VERSION,  # 格式版本
            "requested_per_class": per_class,  # 每类目标数
            "control_hz": 20,  # 控制频率
            "device": torch.cuda.get_device_name(env.device),  # 设备名
            "camera_resolution": list(camera.res),  # 相机分辨率
            "observation_size": OBSERVATION_SIZE,  # 观测维度
            "action_size": ACTION_SIZE,  # 动作维度
            "action_units": "弧度，臂和手均为绝对关节位置",  # 动作单位说明
            "joint_order": list(joint_names(env.robot.arm_ent) + joint_names(env.robot.hand_ent)),  # 关节顺序
            "action_low": env.action_space.low.tolist(),  # 动作下限
            "action_high": env.action_space.high.tolist(),  # 动作上限
            "classes": [item.label for item in CLASSES],  # 类别中文名
            "phases": list(PHASES),  # 阶段列表
            "profiles": [asdict(profile) for profile in PROFILES],  # 抓取配置
            "hold_threshold_m": LIFT_HEIGHT_M,  # 抬升阈值
            "hold_steps": HOLD_STEPS,  # 保持步数
            "episode_files": [],  # 回合文件列表
            "attempts": [],  # 尝试记录列表
            "complete": False,  # 是否完成标志
        }
        for seed in range(start_seed, start_seed + max_seeds):  # 遍历随机种子
            for class_id, spec in enumerate(CLASSES):  # 遍历三个类别
                if counts[class_id] >= per_class:  # 若该类已足量
                    continue  # 跳过
                trace, result = _attempt(  # 尝试采集
                    env, camera, policy, seed=seed, class_id=class_id, preview=counts[class_id] == 0,  # 首个成功样例才预览
                )
                attempt = {"seed": seed, "class_id": class_id, "success": trace is not None, **result}  # 组装尝试记录
                manifest["attempts"].append(attempt)  # 追加尝试记录
                if trace is not None:  # 若采集成功
                    filename = f"seed-{seed:04d}-class-{class_id}.npz"  # 生成文件名
                    save_episode(  # 保存示范
                        output / filename, trace.observations, trace.actions, trace.lift,  # 数据字段
                        trace.contacts, trace.positions, seed=seed, class_id=class_id,  # 其余字段与元数据
                    )
                    if counts[class_id] == 0:  # 若为该类首个成功
                        attempt["preview"] = f"class-{class_id}-grasp.gif"  # 记录预览文件名
                        trace.previews[0].save(  # 保存 GIF 预览
                            output / attempt["preview"], save_all=True,  # 保存所有帧
                            append_images=trace.previews[1:], duration=200, loop=0,  # 追加帧、每帧 200 毫秒、循环
                        )
                    manifest["episode_files"].append({"file": filename, **attempt})  # 追加回合文件记录
                    counts[class_id] += 1  # 该类计数加一
                manifest["success_counts"] = [counts[i] for i in range(len(CLASSES))]  # 更新成功计数
                _write_manifest(output, manifest)  # 写清单
                status = "成功" if trace is not None else result["reason"]  # 状态文本
                print(f"种子 {seed}，{spec.label}：{status}。已保存 {manifest['success_counts']}")  # 打印进度
            if all(counts[i] >= per_class for i in range(len(CLASSES))):  # 若全部类别足量
                manifest["complete"] = True  # 标记完成
                break  # 退出种子循环
        _write_manifest(output, manifest)  # 最终写清单
        return manifest["complete"]  # 返回是否完成
    finally:  # 无论成功失败
        env.close()  # 关闭环境


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)  # 参数解析器
    parser.add_argument("--output", type=Path, default=Path("outputs/sorting_grasps"), help="本地空输出目录")  # 输出目录参数
    parser.add_argument("--per-class", type=int, default=4, help="每类成功示范目标数")  # 每类目标数参数
    parser.add_argument("--max-seeds", type=int, default=20, help="允许遍历的随机种子数")  # 最大种子数参数
    parser.add_argument("--start-seed", type=int, default=0, help="首个随机种子")  # 起始种子参数
    args = parser.parse_args()  # 解析参数
    if not (1 <= args.per_class <= args.max_seeds and args.start_seed >= 0):  # 参数合法性校验
        parser.error("每类数量应为正且不超过种子数，起始种子应为非负数。")  # 非法则报错
    if not torch.cuda.is_available():  # 未检测到 CUDA
        parser.error("未检测到 CUDA，请检查本机仿真环境。")  # 报错
    return 0 if run(args.output, args.per_class, args.max_seeds, args.start_seed) else 2  # 成功返回 0，否则返回 2


if __name__ == "__main__":  # 作为主程序执行
    raise SystemExit(main())  # 以主函数返回值作为退出码
