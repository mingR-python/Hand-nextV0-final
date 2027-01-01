"""用目标相对坐标训练和闭环评估 ACT 桌面抓取策略。"""
# 模块级中文释义：用目标相对坐标训练和闭环评估 ACT 桌面抓取策略。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import hashlib  # 哈希摘要
import json  # JSON 序列化
import math  # 数学函数
import sys  # 系统模块（注入占位模块）
from collections import OrderedDict, deque  # 有序字典与双端队列
from pathlib import Path  # 路径操作
from types import ModuleType  # 动态模块类型

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算
from PIL import Image  # 图像处理库
from torch.nn import functional as F  # 神经网络函数式接口

import dexsuite as ds  # DexSuite 仿真框架
from dexsuite.environments.single.sorting.grasp_data import (  # 导入示范数据模块
    ACTION_SIZE as JOINT_ACTION_SIZE, OBSERVATION_SIZE as JOINT_INPUT_SIZE,  # 关节动作/输入维度（重命名）
    load_episode, policy_observation, save_episode,  # 加载、观测组装、保存函数
)
from dexsuite.environments.single.sorting.grasp_expert import (  # 导入抓取专家模块
    CONTACT_BITS, HOLD_STEPS, LIFT_HEIGHT_M, PHASE_STEPS, GraspExpert, grasp_contacts,  # 接触位、保持步数、抬升阈值、阶段步数、专家类、接触函数
    joint_names, longest_stable_hold, match_reference, rank_detections,  # 关节名、稳定保持、关联实体、检测排序函数
)
from dexsuite.environments.single.sorting.layout import CLASSES  # 物体类别定义
from scripts.collect_sorting_grasps import PROFILES, Trace, _detect  # 采集脚本的抓取配置、轨迹容器、检测函数
from scripts.sorting_demo import CAMERA_NAME, make_sorting_cameras  # 相机名与相机构建函数

KEY = "relative_grasp_features"  # 低维抓取特征的观测键名
CHUNK = 8  # 动作块长度
INPUT_SIZE = 11  # 输入维度（3 类 + 8 阶段独热 + 3 进度）
ACTION_SIZE = 19  # 输出维度（3 腕部位移 + 16 手指关节）
HOMES = (0, 1, 2, 4, 5, 6, 8)  # 归位种子
CORRECTION_SEEDS = (20, 21, 22, 23)  # 纠偏采集种子
DEVELOPMENT_SEEDS = (40, 41, 42, 43, 44)  # 开发评估种子
TEST_SEEDS = (101, 102, 103, 104, 105)  # 盲测种子
SCHEDULE = tuple((i, j / n) for i, n in enumerate(PHASE_STEPS) for j in range(1, n + 1))  # 展平的（阶段, 进度）时序
ROOT = Path("outputs/sorting_grasps")  # 输出根目录
DEFAULT_BASELINE = ROOT / "policy-comparison" / "capacity-target-b1536" / "act.pt"  # 默认基线权重路径


def write_json(path, data):
    temp = path.with_suffix(".tmp")  # 临时文件路径
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")  # 写临时 JSON
    temp.replace(path)  # 原子替换


def make_env(*, device="cuda", task="sorting_demo", cameras=None):
    ds.set_device(device)  # 设置设备
    controller = ds.ControllerOptions("joint_position", {"normalized": False, "clip": True})  # 关节位置控制器
    robot = ds.RobotOptions(single=ds.ArmOptions(  # 单臂机器人选项
        manipulator="franka", gripper="allegro",  # Franka 臂 + Allegro 手
        manipulator_controller=controller, gripper_controller=controller,  # 臂和手都用同一控制器
    ))
    if cameras is None:  # 未显式指定相机
        cameras = make_sorting_cameras(overhead=task in ("sorting_pick_place", "sorting_shape_color"))  # 默认排序相机
    return ds.make(task, robot=robot, n_envs=1, control_hz=20,  # 创建环境
                   cameras=cameras,  # 相机配置
                   render_mode="rgb_array")  # 渲染模式


def wrist_model(env):
    arm = env.robot.arm_ent  # 机械臂实体
    return arm, arm.get_link(env.robot.manip.end_link)  # 返回臂与末端连杆


def wrist_positions(env, commands):
    arm, link = wrist_model(env)  # 取臂与末端连杆
    q_shape = arm.get_qpos().shape  # 关节形状
    return torch.stack([  # 逐命令求正运动学并堆叠
        arm.forward_kinematics(q.reshape(q_shape), links_idx_local=[link.idx_local])[0].reshape(3)  # 末端三维位置
        for q in commands  # 遍历各命令关节
    ])


def smooth(progress):
    return progress * progress * (3 - 2 * progress)  # 平滑步进插值（三次缓动）


def feature(class_id, phase, progress, *, device):
    x = torch.zeros(INPUT_SIZE, device=device)  # 初始化输入向量
    x[class_id] = 1  # 类别独热
    x[3 + phase] = 1  # 阶段独热
    x[8:] = torch.tensor((progress, progress**2, smooth(progress)), device=device)  # 进度三项编码
    return x  # 返回输入向量


def blend_origin(home, origin, phase, progress):
    return home.lerp(origin, smooth(progress)) if phase == 0 else origin  # 接近阶段从归位平滑过渡到目标，否则直接用目标


def visual_origin(env, position, class_id):
    origin = torch.as_tensor(position, device=env.device).clone()  # 视觉目标位置转张量
    center_z = env.table_z + CLASSES[class_id].height / 2  # 物体中心高度
    origin[2] = origin[2].clamp(center_z - 0.003, center_z + 0.003)  # 高度裁剪到中心附近
    return origin  # 返回修正后的原点


def make_actor(config=None):
    # 兼容仓库的 ACT 与官方 robomimic 0.5.0，低维抓取不使用语言条件。
    name = "robomimic.utils.lang_utils"  # 需注入的占位模块名
    if name not in sys.modules:  # 若尚未加载
        module = ModuleType(name)  # 创建动态模块
        module.LANG_EMB_OBS_KEY = "lang_emb"  # 设置语言嵌入键
        sys.modules[name] = module  # 注入系统模块表
    from robomimic.utils.obs_utils import initialize_obs_utils_with_obs_specs  # 导入观测初始化函数
    from scripts.imitation_learning.robomimic.custom_algorithms.act_nets import (  # 导入自定义 ACT 网络
        ActionChunkingTransformerActorNetwork,  # 动作分块 Transformer 网络
    )
    key = KEY if config is None else "grasp_features"  # 选择观测键
    initialize_obs_utils_with_obs_specs({"obs": {"low_dim": [key]}})  # 注册低维观测规格
    encoder = {"low_dim": {"core_class": None, "core_kwargs": {},  # 低维编码器配置（无核心网络）
                            "obs_randomizer_class": None, "obs_randomizer_kwargs": {}}}  # 无观测随机化
    if config is not None:  # 若有配置（旧大 ACT 权重）
        return ActionChunkingTransformerActorNetwork(  # 按配置构建网络
            obs_shapes=OrderedDict([(key, (JOINT_INPUT_SIZE,))]), ac_dim=JOINT_ACTION_SIZE,  # 输入输出维度
            observation_horizon=1, action_horizon=CHUNK,  # 观测与动作视野
            transformer_embed_dim=config["width"], transformer_num_layers=config["decoder_layers"],  # Transformer 参数
            transformer_num_heads=8, transformer_feedforward_dim=config["ff_width"],  # 头数与前馈维度
            detr_encoder_num_layers=config["encoder_layers"], detr_feedforward_dim=config["ff_width"],  # DETR 编码器
            cvae_num_encoder_layers=config["cvae_layers"], cvae_num_heads=8,  # CVAE 编码器
            cvae_feedforward_dim=config["ff_width"], latent_dim=32, backbone_pretrained=False,  # CVAE 参数
            encoder_kwargs=encoder,  # 编码器配置
        )
    return ActionChunkingTransformerActorNetwork(  # 默认小 ACT 网络
        obs_shapes=OrderedDict([(KEY, (INPUT_SIZE,))]), ac_dim=ACTION_SIZE,  # 输入输出维度
        observation_horizon=1, action_horizon=CHUNK,  # 观测与动作视野
        transformer_embed_dim=64, transformer_num_layers=2,  # Transformer 维度与层数
        transformer_num_heads=4, transformer_feedforward_dim=128,  # 头数与前馈维度
        transformer_emb_dropout=0.0, transformer_attn_dropout=0.0,  # 嵌入与注意力 dropout
        transformer_block_output_dropout=0.0,  # 块输出 dropout
        detr_encoder_num_layers=2, detr_feedforward_dim=128,  # DETR 编码器
        cvae_num_encoder_layers=2, cvae_num_heads=4, cvae_feedforward_dim=128,  # CVAE 编码器
        cvae_dropout=0.0, latent_dim=8, backbone_pretrained=False,  # CVAE dropout 与隐维度
        encoder_kwargs=encoder,  # 编码器配置
    )


class BaselineController:
    """以既有的大 ACT 权重执行专家接管前的实际动作。"""
    # 中文释义：用既有的大 ACT 权重执行专家接管前的实际动作。

    def __init__(self, env, path):
        self.weights = torch.load(path, map_location=env.device, weights_only=True)  # 加载基线权重
        if self.weights["joint_order"] != list(joint_names(env.robot.arm_ent) + joint_names(env.robot.hand_ent)):  # 关节顺序不一致
            raise ValueError("旧 ACT 权重与仿真关节顺序不一致。")  # 报错
        self.model = make_actor(self.weights["config"]).to(env.device).eval()  # 按配置构建网络并切换评估
        self.model.load_state_dict(self.weights["model"])  # 加载参数
        self.device = env.device  # 设备
        self.chunks = deque(maxlen=CHUNK)  # 动作块队列（最大长度 CHUNK）

    def reset(self):
        self.chunks.clear()  # 清空动作块队列

    @torch.inference_mode()  # 推理模式装饰器
    def act(self, features):
        w = self.weights  # 权重字典别名
        x = (features.to(self.device) - w["observation_mean"]) / w["observation_scale"]  # 归一化输入
        self.chunks.append(self.model({"grasp_features": x.view(1, 1, -1)})[0])  # 前向并缓存动作块
        count = len(self.chunks)  # 已缓存块数
        coeffs = [math.exp(-0.01 * i) for i in range(count)]  # 指数衰减权重
        action = sum(chunk[count - 1 - i] * coeffs[i] for i, chunk in enumerate(self.chunks)) / sum(coeffs)  # 加权融合
        return (action * w["action_scale"] + w["action_center"]).clamp(w["action_low"], w["action_high"])  # 反归一化并裁剪


def correction(env, camera, baseline, seed, class_id, intervention, video):
    obs, _ = env.reset(seed=seed)  # 重置环境
    nominal_quat = obs["state"]["manipulator"]["eef_quat"].flatten().clone()  # 记录名义腕部朝向
    _, (objects, _) = _detect(obs, camera)  # 检测开局物体
    initial = rank_detections(objects, class_id)  # 排序候选
    if not initial:  # 无候选
        return None, {"reason": "相机未识别目标"}, {}  # 返回失败
    selected = initial[0]  # 选首个候选
    baseline.reset()  # 重置基线控制器
    prefix_obs, prefix_actions = [], []  # 前缀观测与动作列表
    for phase, progress in SCHEDULE[:intervention]:  # 执行到接管点之前
        _, (objects, targets) = _detect(obs, camera)  # 检测
        state = obs["state"]  # 读取状态
        x = policy_observation(objects, targets, state["manipulator"]["qpos"],  # 组装观测
                               state["gripper"]["qpos"], selected, phase, progress)  # 手关节、选中物体、阶段进度
        action = baseline.act(x)  # 基线动作
        prefix_obs.append(x.numpy())  # 记录观测
        prefix_actions.append(action.cpu().numpy())  # 记录动作
        obs, _, terminated, truncated, _ = env.step(action)  # 执行一步
        if terminated.item() or truncated.item():  # 回合提前结束
            return None, {"reason": "纠偏前回合提前结束"}, {}  # 返回失败
    rgb, (objects, _) = _detect(obs, camera)  # 接管时检测
    visible = rank_detections(objects, class_id)  # 排序候选
    record = {  # 组装记录
        "before_position_m": list(selected.position_m),  # 接管前位置
        "intervention_stage": SCHEDULE[intervention - 1][0],  # 接管阶段
        "intervention_steps": intervention,  # 接管步数
    }
    prefix = {"observations": np.asarray(prefix_obs), "actions": np.asarray(prefix_actions)}  # 前缀数据
    if not visible:  # 接管时未识别到目标
        return None, {**record, "reason": "纠偏时未重新识别到目标"}, prefix  # 返回失败
    updated = min(visible, key=lambda d: np.linalg.norm(np.subtract(d.position_m, selected.position_m)))  # 取最近检测
    if np.linalg.norm(np.subtract(updated.position_m, selected.position_m)) > 0.05:  # 位置偏移过大
        return None, {**record, "reason": "纠偏时目标发生较大位移或遮挡"}, prefix  # 返回失败
    expert = GraspExpert(env, obs)  # 创建抓取专家
    # 保留桌面抓型的腕部朝向，从接管时测到的位置和关节状态重新求解。
    expert.initial_quat = nominal_quat  # 使用名义朝向
    record["recovery_wrist_m"] = expert.initial_eef.tolist()  # 记录接管腕部位置
    record["selected_position_m"] = list(updated.position_m)  # 记录选中位置
    plan = expert.plan(updated, PROFILES[class_id])  # 专家规划
    reference = match_reference(env, updated)  # 关联验收实体
    if plan is None or reference is None:  # 规划失败或无法关联
        return None, {**record, "reason": "纠偏轨迹不可达或无法关联验收实体"}, prefix  # 返回失败
    z0 = reference.get_pos()[2].item()  # 初始高度
    trace = Trace(previews=[Image.fromarray(rgb)])  # 创建轨迹容器并带首帧预览
    for t, step in enumerate(plan):  # 逐规划步执行
        rgb, (objects, targets) = _detect(obs, camera)  # 检测
        state = obs["state"]  # 读取状态
        trace.observations.append(policy_observation(  # 记录观测
            objects, targets, state["manipulator"]["qpos"], state["gripper"]["qpos"],  # 视觉、关节
            updated, step.phase, step.progress,  # 更新后的目标、阶段进度
        ).numpy())
        trace.actions.append(step.action.cpu().numpy())  # 记录动作
        obs, _, terminated, truncated, _ = env.step(step.action)  # 执行一步
        if terminated.item() or truncated.item():  # 回合提前结束
            return None, {**record, "reason": "纠偏期间回合提前结束"}, prefix  # 返回失败
        p = reference.get_pos().cpu().numpy()  # 物体位置
        trace.positions.append(p)  # 记录位置
        trace.lift.append(float(p[2] - z0))  # 记录抬升
        trace.contacts.append(grasp_contacts(env.robot.hand_ent, reference))  # 记录接触
        if video and t % 5 == 0:  # 录像且每 5 步
            trace.previews.append(Image.fromarray(rgb))  # 追加预览帧
    record["final_hold_steps"] = longest_stable_hold(trace.lift[-HOLD_STEPS:], trace.contacts[-HOLD_STEPS:])  # 末段保持
    record["peak_lift_m"] = max(trace.lift)  # 峰值抬升
    if record["final_hold_steps"] != HOLD_STEPS:  # 保持未达标
        return None, {**record, "reason": "纠偏后末段保持未达标"}, prefix  # 返回失败
    if video:  # 若需录像
        save_animation(trace.previews, video)  # 保存动画
    return trace, record, prefix  # 返回轨迹、记录与前缀


def collect(args):
    env = make_env()  # 创建环境
    try:  # 采集流程
        # 闭指阶段接管后仍保留完整的专家纠偏和验收时段。
        env.horizon = max(env.horizon, 78 + len(SCHEDULE) + 1)  # 延长回合长度
        camera = env.camera_sys.get_camera(CAMERA_NAME)  # 获取相机
        controller = BaselineController(env, args.baseline)  # 创建基线控制器
        report = {"episode_files": [], "attempts": [], "checkpoint": str(args.baseline),  # 报告字典初始字段
                  "checkpoint_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),  # 基线权重哈希
                  "correction_seeds": CORRECTION_SEEDS, "development_seeds": DEVELOPMENT_SEEDS,  # 种子分组
                  "heldout_seeds": TEST_SEEDS, "control_hz": 20, "horizon": env.horizon}  # 盲测种子、频率、回合长
        args.output.mkdir(parents=True, exist_ok=False)  # 创建输出目录
        for seed in CORRECTION_SEEDS:  # 遍历纠偏种子
            for class_id, spec in enumerate(CLASSES):  # 遍历类别
                intervention = (20, 56, 78)[(seed + class_id) % 3]  # 按种子类别轮换取接管步数
                stem = f"seed-{seed:04d}-class-{class_id}"  # 文件名前缀
                trace, record, prefix = correction(  # 执行纠偏采集
                    env, camera, controller, seed, class_id, intervention,  # 环境、相机、控制器、种子类别接管步数
                    args.output / f"{stem}.gif" if seed == CORRECTION_SEEDS[0] else None,  # 首个种子才录像
                )
                if prefix:  # 若有前缀数据
                    np.savez_compressed(args.output / f"{stem}-prefix.npz", **prefix)  # 保存前缀
                    record["prefix_file"] = f"{stem}-prefix.npz"  # 记录前缀文件名
                record.update(seed=seed, class_id=class_id, success=trace is not None)  # 补充元数据
                report["attempts"].append(record)  # 追加尝试记录
                if trace is not None:  # 采集成功
                    path = args.output / f"{stem}.npz"  # 示范路径
                    save_episode(path, trace.observations, trace.actions, trace.lift, trace.contacts,  # 保存示范
                                 trace.positions, seed=seed, class_id=class_id)  # 位置与元数据
                    report["episode_files"].append({"file": path.name, **record})  # 追加回合文件
                write_json(args.output / "manifest.json", report)  # 写清单
                print("纠偏", seed, spec.label, intervention, record.get("reason", "通过"), flush=True)  # 打印进度
    finally:  # 无论成功失败
        env.close()  # 关闭环境


def labels(args):
    env = make_env()  # 创建环境
    try:  # 标签构建流程
        args.output.mkdir(parents=True, exist_ok=False)  # 创建输出目录
        entries = []  # 条目列表
        inputs, targets = [], []  # 输入与目标列表
        for root in (args.dataset, args.corrections):  # 遍历数据集与纠偏目录
            if root is None:  # 若目录为空
                continue  # 跳过
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))  # 读取清单
            for row in manifest["episode_files"]:  # 逐回合处理
                seed, class_id = row["seed"], row["class_id"]  # 种子与类别
                if seed not in (*HOMES, *CORRECTION_SEEDS, 3):  # 不在训练种子集内
                    continue  # 跳过
                episode = load_episode(root / row["file"])  # 加载示范
                obs = torch.as_tensor(episode["observations"], device=env.device)  # 观测转张量
                actions = torch.as_tensor(episode["actions"], device=env.device)  # 动作转张量
                if len(obs) != len(SCHEDULE):  # 长度与时序不一致
                    raise ValueError("示范长度与接近至保持的时序不一致。")  # 报错
                home = wrist_positions(env, obs[:1, 54:61])[0]  # 由观测关节求归位腕部位
                origin = visual_origin(env, obs[0, 80:83], class_id)  # 目标原点
                positions = wrist_positions(env, actions[:, :7])  # 动作对应腕部位置序列
                origins = torch.stack([blend_origin(home, origin, *row) for row in SCHEDULE])  # 各步插值原点
                x = torch.stack([feature(class_id, *row, device=env.device) for row in SCHEDULE])  # 输入特征序列
                progress = torch.arange(len(x), device=env.device)  # 进度索引
                future = (progress[:, None] + torch.arange(CHUNK, device=env.device)).clamp_max(len(x) - 1)  # 未来动作块索引
                y = torch.cat((positions - origins, actions[:, 7:]), dim=-1)  # 目标 = 相对位移 + 手指关节
                inputs.append(x.cpu().numpy())  # 追加输入
                targets.append(y[future].cpu().numpy())  # 追加未来块目标
                entries.append({"seed": seed, "class_id": class_id, "path": str(root / row["file"])})  # 记录条目
            print("已转换", root, len(entries), "条", flush=True)  # 打印进度
        np.savez_compressed(args.output / "labels.npz", inputs=np.asarray(inputs), targets=np.asarray(targets),  # 保存标签
                            seeds=np.asarray([r["seed"] for r in entries]))  # 保存种子
        write_json(args.output / "labels.json", {"episodes": entries, "sampling_hz": 20,  # 写标签元数据
                                                   "chunk_steps": CHUNK, "test_seeds": TEST_SEEDS})  # 块长与测试种子
    finally:  # 无论成功失败
        env.close()  # 关闭环境


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)  # 创建输出目录
    device = torch.device("cuda")  # 使用 CUDA
    torch.manual_seed(0)  # 固定随机种子
    torch.set_num_threads(2)  # 限制线程数
    torch.set_float32_matmul_precision("high")  # 高精度矩阵乘
    torch.cuda.set_per_process_memory_fraction(0.85)  # 限制显存占用比例
    label_path = args.labels / "labels.npz"  # 标签路径
    with np.load(label_path) as data:  # 加载标签
        seeds = sorted(set(data["seeds"].tolist()))  # 去重排序种子
        if set(seeds) & set((*DEVELOPMENT_SEEDS, *TEST_SEEDS)):  # 混入评估种子
            raise ValueError("标签文件包含开发评估或盲测场景。")  # 报错
        train_mask = np.isin(data["seeds"], (*HOMES, *CORRECTION_SEEDS))  # 训练掩码
        val_mask = data["seeds"] == 3  # 验证掩码（种子 3）
        x, y = (torch.from_numpy(data[k][train_mask]).flatten(0, 1).to(device) for k in ("inputs", "targets"))  # 训练数据
        val_x, val_y = (torch.from_numpy(data[k][val_mask]).flatten(0, 1).to(device) for k in ("inputs", "targets"))  # 验证数据
    low, high = y.amin((0, 1)), y.amax((0, 1))  # 目标最小与最大值
    center = (high + low) / 2  # 目标中心
    scale = ((high - low) / 2).clamp_min(0.03)  # 目标尺度（下限 0.03）
    y = (y - center) / scale  # 归一化目标
    model = make_actor().to(device)  # 构建 ACT 网络
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)  # AdamW 优化器
    stats = []  # 指标列表
    metadata = {"train_seeds": [seed for seed in seeds if seed != 3], "validation_seeds": [3],  # 训练与验证种子
                "labels_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),  # 标签哈希
                "chunk_steps": CHUNK, "parameters": sum(p.numel() for p in model.parameters()),  # 块长与参数量
                "train_anchors": len(x), "validation_anchors": len(val_x), "batch": args.batch, "lr": args.lr}  # 锚点数与超参
    best = math.inf  # 最优分数初值
    for t in range(1, args.updates + 1):  # 训练循环
        rows = torch.randint(len(x), (args.batch,), device=device)  # 随机采样批次索引
        batch_x, batch_y = {KEY: x[rows, None]}, y[rows]  # 批次输入与目标
        model.train()  # 训练模式
        optimizer.zero_grad(set_to_none=True)  # 清零梯度
        sampled, mu, logvar = model.forward_train(batch_x, batch_y)  # 前向训练（含 CVAE 采样与参数）
        kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(-1).mean()  # KL 散度
        deterministic = model(batch_x)  # 确定性前向
        loss = weighted_error(deterministic, batch_y) + 0.25 * weighted_error(sampled, batch_y) + 0.02 * kl  # 总损失
        loss.backward()  # 反向传播
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)  # 梯度裁剪
        optimizer.step()  # 更新参数
        if t % 250 == 0 or t == args.updates:  # 定期或最终评估
            model.eval()  # 评估模式
            with torch.inference_mode():  # 推理模式
                error = (torch.cat([model({KEY: b[:, None]}) for b in val_x.split(128)]) * scale + center - val_y).abs()  # 验证误差
                wrist = error[..., :3].mean().item()  # 腕部平均误差
                hand = error[..., 3:].mean().item()  # 手指平均误差
            score = wrist / 0.02 + hand / 0.2  # 综合选择分数
            record = {"updates": t, "loss": loss.item(), "validation_wrist_mae_m": wrist,  # 组装指标记录
                      "validation_hand_mae_rad": hand, "selection_metric": score,  # 手指误差与选择分数
                      "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2}  # 峰值显存（MiB）
            stats.append(record)  # 追加指标
            write_json(args.output / "training.json", {**metadata, "metrics": stats})  # 写训练日志
            if score < best:  # 更优则保存
                best = score  # 更新最优
                torch.save({"model": model.state_dict(), "center": center, "scale": scale,  # 保存模型与统计量
                            "updates": t, **metadata}, args.output / "act.pt")  # 保存到 act.pt
            print("训练", t, "验证腕部", round(wrist * 1000, 2), "毫米，手指", round(hand, 4), "弧度", flush=True)  # 打印进度


def weighted_error(pred, target):
    # 腕部的三个分量与灵巧手的十六个分量各占一半权重。
    return F.l1_loss(pred[..., :3], target[..., :3]) + F.l1_loss(pred[..., 3:], target[..., 3:])  # 腕部与手指 L1 之和


def solve(arm, link, quat, qpos, position):
    q, error = arm.inverse_kinematics(  # 逆运动学求解
        link, pos=position, quat=quat, init_qpos=qpos, max_samples=1, max_solver_iters=40,  # 连杆、位姿、初值、迭代上限
        pos_tol=0.001, rot_tol=0.012, return_error=True,  # 位置与旋转容差并返回误差
    )
    if not torch.isfinite(q).all() or error[:3].norm() > 0.004 or error[3:].norm() > 0.035:  # 解无效或误差过大
        return None  # 返回空
    return q  # 返回关节解


def smooth_prediction(sequence):
    """把网络动作块投影到连续轨迹，只使用阶段进度和模型预测。"""
    wrist_basis, hand_basis = [], []  # 腕部与手部基向量列表
    for phase, progress in SCHEDULE:  # 逐阶段进度
        s = smooth(progress)  # 平滑系数
        wrist_basis.append(((s, 0, 0), (1 - s, s, 0), (0, 1, 0),  # 按阶段选择腕部插值基
                            (0, 1 - s, s), (0, 0, 1))[phase])  # 五个阶段的基
        closure = (0, 0, s, 1, 1)[phase]  # 各阶段闭合程度
        hand_basis.append((1 - closure, closure))  # 手部开合基
    wrist_basis = sequence.new_tensor(wrist_basis)  # 腕部基转张量
    hand_basis = sequence.new_tensor(hand_basis)  # 手部基转张量
    wrist = wrist_basis @ torch.linalg.lstsq(wrist_basis, sequence[:, :3]).solution  # 最小二乘拟合腕部轨迹
    hand = hand_basis @ torch.linalg.lstsq(hand_basis, sequence[:, 3:]).solution  # 最小二乘拟合手部轨迹
    return torch.cat((wrist, hand), dim=-1)  # 拼接腕部与手部轨迹


@torch.inference_mode()  # 推理模式装饰器
def predict_episode(model, class_id, device, scale, center, *, smooth_actions):
    x = torch.stack([feature(class_id, *row, device=device) for row in SCHEDULE])  # 输入特征序列
    chunks = model({KEY: x[:, None]}) * scale + center  # 前向并反归一化动作块
    aligned = []  # 对齐后的动作列表
    for t in range(len(SCHEDULE)):  # 逐时间步
        usable = min(t + 1, CHUNK)  # 可用的块内索引数
        values = torch.stack([chunks[t - i, i] for i in range(usable)])  # 收集对角线动作
        weights = torch.tensor([math.exp(-0.25 * i) for i in range(usable)], device=device)  # 指数衰减权重
        aligned.append((values * weights[:, None]).sum(0) / weights.sum())  # 加权平均
    sequence = torch.stack(aligned)  # 堆叠为序列
    return smooth_prediction(sequence) if smooth_actions else sequence  # 可选平滑后返回


def save_animation(frames, path):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=200, loop=0)  # 保存 GIF 动画


def evaluate_episode(env, camera, predictions, seed, class_id, video=None, capture=None):
    obs, _ = env.reset(seed=seed)  # 重置环境
    rgb, (objects, _) = _detect(obs, camera)  # 检测
    if capture is not None:  # 若有录制回调
        capture()  # 录制一帧
    state = obs["state"]["manipulator"]  # 机械臂状态
    home, quat = state["eef_pos"].flatten(), state["eef_quat"].flatten()  # 归位位置与朝向
    arm, link = wrist_model(env)  # 取臂与末端连杆
    initial_q = arm.get_qpos().flatten().clone()  # 初始关节
    # 用网络预测的整条腕部轨迹筛选可达视觉候选，全程不调用专家。
    for selected in rank_detections(objects, class_id):  # 逐个候选
        origin = visual_origin(env, selected.position_m, class_id)  # 目标原点
        positions = torch.stack([p[:3] + blend_origin(home, origin, *row)  # 叠加插值原点的腕部轨迹
                                 for p, row in zip(predictions, SCHEDULE, strict=True)])  # 预测与进度对齐
        q = initial_q  # 初值关节
        for position in positions:  # 逐点求解逆运动学
            q = solve(arm, link, quat, q, position)  # 求解
            if q is None:  # 不可达
                break  # 跳出
        if q is not None:  # 全程可达
            break  # 选用该候选
    else:  # 所有候选都不可达
        return {"success": False, "reason": "视觉目标未通过网络轨迹的逆运动学检查", "actions_executed": 0}  # 返回失败
    reference = match_reference(env, selected)  # 关联验收实体
    initial_pos = reference.get_pos().cpu().numpy().copy() if reference is not None else None  # 初始位置
    frames = [Image.fromarray(rgb)] if video is not None else []  # 视频帧列表
    positions_after, lift, contacts, sent, actual_wrist = [], [], [], [], []  # 各记录列表
    low, high = (torch.as_tensor(a, device=env.device) for a in (env.action_space.low, env.action_space.high))  # 动作上下限
    reason = None  # 失败原因
    for t, (position, p) in enumerate(zip(positions, predictions, strict=True)):  # 逐预测步执行
        # 每一步用实测关节位置初始化逆运动学，再将网络手指关节指令拼接到臂的动作。
        q = solve(arm, link, quat, arm.get_qpos().flatten(), position)  # 实时逆运动学
        if q is None:  # 不可达
            reason = "实时逆运动学不可达"  # 记录原因
            break  # 跳出
        action = torch.cat((q, p[3:])).clamp(low, high)  # 拼接臂关节与手指指令并裁剪
        obs, _, terminated, truncated, _ = env.step(action)  # 执行一步
        sent.append(action.cpu().tolist())  # 记录动作
        actual_wrist.append(obs["state"]["manipulator"]["eef_pos"].flatten().cpu().tolist())  # 记录实际腕部位置
        if reference is not None:  # 若有关联实体
            observed = reference.get_pos().cpu().numpy().copy()  # 物体位置
            positions_after.append(observed.tolist())  # 记录位置
            lift.append(float(observed[2] - initial_pos[2]))  # 记录抬升
            contacts.append(grasp_contacts(env.robot.hand_ent, reference))  # 记录接触
        if capture is not None:  # 若有录制回调
            capture()  # 录制一帧
        if video is not None and ((t + 1) % 4 == 0 or t == len(predictions) - 1):  # 录像间隔或末帧
            frames.append(Image.fromarray(obs["cameras"][CAMERA_NAME]["rgb"].cpu().numpy()))  # 追加帧
        if terminated.item() or truncated.item():  # 回合提前结束
            reason = "回合提前结束"  # 记录原因
            break  # 跳出
    hold = longest_stable_hold(lift[-HOLD_STEPS:], contacts[-HOLD_STEPS:])  # 末段保持
    if video is not None:  # 若需录像
        save_animation(frames, video)  # 保存动画
    return {"success": reason is None and hold == HOLD_STEPS, "actions_executed": len(sent),  # 成功标志与执行步数
            "reason": reason or ("未匹配到验收实体" if reference is None else None),  # 失败原因
            "selected_position_m": selected.position_m, "final_hold_steps": hold,  # 选中位置与保持步数
            "peak_lift_m": max(lift or [0]), "final_lift_m": lift[-1] if lift else 0,  # 峰值与最终抬升
            "video": video.name if video is not None else None,  # 视频文件名
            "lift_m": lift, "contacts": contacts, "position_world_m": positions_after,  # 抬升、接触、位置序列
            "actions_rad": sent, "command_wrist_m": positions.cpu().tolist(), "actual_wrist_m": actual_wrist}  # 动作、指令与实测腕部


def evaluate(args):
    seeds = TEST_SEEDS if args.split == "test" else DEVELOPMENT_SEEDS  # 选择评估种子
    args.output.mkdir(parents=True, exist_ok=False)  # 创建输出目录
    env = make_env()  # 创建环境
    try:  # 评估流程
        camera = env.camera_sys.get_camera(CAMERA_NAME)  # 获取相机
        weights = torch.load(args.checkpoint, map_location=env.device, weights_only=True)  # 加载权重
        if set(seeds) & set(weights.get("train_seeds", []) + weights.get("validation_seeds", [])):  # 与训练集重叠
            raise ValueError("闭环评估场景与权重的训练记录重叠。")  # 报错
        model = make_actor().to(env.device).eval()  # 构建并评估模式
        model.load_state_dict(weights["model"])  # 加载参数
        predictions = [predict_episode(model, i, env.device, weights["scale"], weights["center"],  # 逐类预测轨迹
                                       smooth_actions=args.smooth_actions)  # 是否平滑
                       for i in range(len(CLASSES))]  # 遍历类别
        report = {"checkpoint": str(args.checkpoint), "split": args.split, "seeds": seeds,  # 报告字段
                  "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),  # 权重哈希
                  "classes": [c.label for c in CLASSES], "control_hz": 20, "contact_bits": CONTACT_BITS,  # 类别、频率、接触位
                  "lift_threshold_m": LIFT_HEIGHT_M, "hold_steps": HOLD_STEPS, "episodes": [],  # 抬升阈值、保持步数
                  "smooth_actions": args.smooth_actions,  # 是否平滑
                  "arm_control": "ACT 腕部位移，实时关节反馈初始化逆运动学", "hand_control": "ACT 手指关节位置"}  # 控制方式说明
        for seed in seeds:  # 遍历种子
            for class_id, spec in enumerate(CLASSES):  # 遍历类别
                stem = f"seed-{seed:04d}-class-{class_id}"  # 文件名前缀
                result = evaluate_episode(env, camera, predictions[class_id], seed, class_id, args.output / f"{stem}.gif")  # 评估
                result.update(seed=seed, class_id=class_id)  # 补充元数据
                write_json(args.output / f"{stem}.json", result)  # 写单回合 JSON
                report["episodes"].append({k: v for k, v in result.items() if not isinstance(v, list)})  # 追加标量结果
                per_class = [sum(r["success"] and r["class_id"] == i for r in report["episodes"])  # 各类成功数
                             for i in range(len(CLASSES))]  # 遍历类别
                report["successes_by_class"] = per_class  # 记录各类成功数
                report["successes"] = sum(per_class)  # 总成功数
                report["passed"] = len(report["episodes"]) == 15 and sum(per_class) >= 12 and min(per_class) >= 3  # 是否达标
                write_json(args.output / "summary.json", report)  # 写摘要
                print(args.split, seed, spec.label, "通过" if result["success"] else "未通过",  # 打印结果
                      "抬升", round(result["peak_lift_m"] * 100, 2) if "peak_lift_m" in result else 0,  # 抬升厘米
                      "厘米，保持", result.get("final_hold_steps", 0), "步", flush=True)  # 保持步数
    finally:  # 无论成功失败
        env.close()  # 关闭环境


def main():
    parser = argparse.ArgumentParser(description=__doc__)  # 参数解析器
    subs = parser.add_subparsers(dest="command", required=True)  # 子命令
    for command in (collect, labels, train, evaluate):  # 遍历四个子命令
        sub = subs.add_parser(command.__name__)  # 添加子命令
        sub.add_argument("--output", type=Path, required=True)  # 输出目录参数
        sub.set_defaults(run=command)  # 绑定执行函数
        if command is collect:  # collect 子命令参数
            sub.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)  # 基线权重
        elif command is labels:  # labels 子命令参数
            sub.add_argument("--dataset", type=Path, required=True)  # 数据集目录
            sub.add_argument("--corrections", type=Path)  # 纠偏目录
        elif command is train:  # train 子命令参数
            sub.add_argument("--labels", type=Path, required=True)  # 标签目录
            sub.add_argument("--batch", type=int, default=128)  # 批次大小
            sub.add_argument("--updates", type=int, default=3000)  # 更新次数
            sub.add_argument("--lr", type=float, default=0.001)  # 学习率
        elif command is evaluate:  # evaluate 子命令参数
            sub.add_argument("--split", choices=("dev", "test"), required=True)  # 数据划分
            sub.add_argument("--checkpoint", type=Path, required=True)  # 权重路径
            sub.add_argument("--smooth-actions", action="store_true")  # 平滑开关
    args = parser.parse_args()  # 解析参数
    args.run(args)  # 执行对应子命令


if __name__ == "__main__":  # 作为主程序执行
    main()  # 调用主函数
