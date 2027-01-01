"""以相同数据和仿真条件训练 BC-T，并与冻结的 ACT 对照。"""
# 模块级中文释义：以相同数据和仿真条件训练 BC-T，并与冻结的 ACT 对照。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import hashlib  # 哈希摘要
import json  # JSON 序列化
import math  # 数学函数
import sys  # 系统模块（注入占位模块）
from collections import OrderedDict  # 有序字典
from pathlib import Path  # 路径操作
from time import perf_counter  # 高精度计时
from types import ModuleType  # 动态模块类型

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算

from scripts import train_sorting_act as act  # 导入 ACT 训练脚本为 act

HISTORY = 8  # 历史观测窗口长度
PAIRED_SEEDS = (111, 112, 113, 114, 115)  # 配对评估种子
METHODS = ("BC-T", "ACT")  # 方法列表
ROOT = Path("outputs/sorting_grasps/act-object-relative")  # 输出根目录
DEFAULT_LABELS = ROOT / "relative-labels-v2" / "labels.npz"  # 默认标签路径
DEFAULT_ACT = ROOT / "train-v2" / "act.pt"  # 默认 ACT 权重路径


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()  # 计算文件 SHA-256 摘要


def make_actor():
    # 低维策略省略 robomimic 的可选语言编码器。
    name = "robomimic.utils.lang_utils"  # 需注入的占位模块名
    if name not in sys.modules:  # 若尚未加载
        module = ModuleType(name)  # 创建动态模块
        module.LANG_EMB_OBS_KEY = "lang_emb"  # 设置语言嵌入键
        sys.modules[name] = module  # 注入系统模块表
    from robomimic.models.policy_nets import TransformerGMMActorNetwork  # 导入 Transformer GMM 策略网络
    from robomimic.utils.obs_utils import initialize_obs_utils_with_obs_specs  # 导入观测初始化函数

    initialize_obs_utils_with_obs_specs({"obs": {"low_dim": [act.KEY]}})  # 注册低维观测规格
    return TransformerGMMActorNetwork(  # 构建 BC-T 网络
        obs_shapes=OrderedDict([(act.KEY, (act.INPUT_SIZE,))]), ac_dim=act.ACTION_SIZE,  # 输入输出维度
        transformer_embed_dim=64, transformer_num_layers=2, transformer_num_heads=4,  # Transformer 参数
        transformer_context_length=HISTORY, transformer_emb_dropout=0.0,  # 上下文长度与嵌入 dropout
        transformer_attn_dropout=0.0, transformer_block_output_dropout=0.0,  # 注意力与块输出 dropout
        num_modes=5, min_std=0.02, low_noise_eval=False,  # 混合模态数、最小标准差、低噪评估
        encoder_kwargs={"low_dim": {"core_class": None, "core_kwargs": {},  # 低维编码器配置
                                     "obs_randomizer_class": None, "obs_randomizer_kwargs": {}}},  # 无观测随机化
    )


def history_windows(x):
    """沿回合时间轴取最近八帧，开头用首帧补齐。"""
    time = torch.arange(x.shape[-2], device=x.device)  # 时间轴索引
    offsets = torch.arange(1 - HISTORY, 1, device=x.device)  # 相对偏移（含负数用于首帧补齐）
    indices = (time[:, None] + offsets).clamp_min(0)  # 计算索引并裁剪到非负
    return x[..., indices, :]  # 按索引取历史窗口


def action_errors(predicted, target):
    error = (predicted - target).abs()  # 绝对误差
    return {"wrist_mae_m": error[..., :3].mean().item(),  # 腕部平均误差（米）
            "hand_mae_rad": error[..., 3:].mean().item()}  # 手指平均误差（弧度）


def train(args):
    torch.manual_seed(0)  # 固定随机种子
    torch.set_num_threads(2)  # 限制线程数
    device = torch.device(args.device)  # 解析设备
    if device.type == "cuda":  # CUDA 专用设置
        torch.set_float32_matmul_precision("high")  # 高精度矩阵乘
        torch.cuda.set_per_process_memory_fraction(0.85)  # 限制显存占用比例
    reference = torch.load(args.act, map_location="cpu", weights_only=True)  # 加载冻结 ACT 权重
    digest = file_hash(args.labels)  # 标签哈希
    if digest != reference["labels_sha256"]:  # 标签与 ACT 记录不一致
        raise ValueError("标签与冻结 ACT 权重的训练数据不一致。")  # 报错
    train_seeds, val_seeds = reference["train_seeds"], reference["validation_seeds"]  # 读取种子划分
    with np.load(args.labels, allow_pickle=False) as data:  # 加载标签
        train_mask = np.isin(data["seeds"], train_seeds)  # 训练掩码
        val_mask = np.isin(data["seeds"], val_seeds)  # 验证掩码
        if not (train_mask | val_mask).all() or (train_mask & val_mask).any():  # 划分不完整或有重叠
            raise ValueError("标签的训练和验证场景分组不一致。")  # 报错
        inputs = torch.as_tensor(data["inputs"], device=device)  # 输入转张量
        targets = torch.as_tensor(data["targets"], device=device)  # 目标转张量
    windows = history_windows(inputs)  # 构建历史窗口
    x = windows[train_mask].flatten(0, 1)  # 训练输入展平
    y = targets[train_mask, :, 0].flatten(0, 1)  # 训练目标（取第一帧）
    val_x = windows[val_mask].flatten(0, 1)  # 验证输入展平
    val_y = targets[val_mask, :, 0].flatten(0, 1)  # 验证目标
    if not 1 <= args.batch <= len(x) or args.updates < 1 or args.lr <= 0:  # 超参合法性
        raise ValueError("批量、更新次数和学习率必须落在可用范围。")  # 报错
    if (len(x), len(val_x)) != (reference["train_anchors"], reference["validation_anchors"]):  # 锚点数量不一致
        raise ValueError("标签的训练和验证锚点数量与 ACT 记录不一致。")  # 报错
    center, scale = (reference[k].to(device) for k in ("center", "scale"))  # 读取目标中心与尺度
    y = (y - center) / scale  # 归一化目标
    model = make_actor().to(device)  # 构建 BC-T 网络
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)  # AdamW 优化器
    args.output.mkdir(parents=True, exist_ok=False)  # 创建输出目录
    report = {  # 组装报告字典
        "method": "BC-T", "device": str(device), "train_seeds": train_seeds,  # 方法、设备、训练种子
        "validation_seeds": val_seeds, "labels_sha256": digest, "history": HISTORY,  # 验证种子、标签哈希、历史长度
        "parameters": sum(p.numel() for p in model.parameters()), "train_anchors": len(x),  # 参数量与训练锚点数
        "validation_anchors": len(val_x), "batch": args.batch, "lr": args.lr,  # 验证锚点数与超参
        "requested_updates": args.updates, "metrics": [],  # 目标更新数与指标列表
    }
    start = perf_counter()  # 计时起点
    best = math.inf  # 最优分数初值
    for t in range(1, args.updates + 1):  # 训练循环
        rows = torch.randint(len(x), (args.batch,), device=device)  # 采样批次索引
        model.train()  # 训练模式
        optimizer.zero_grad(set_to_none=True)  # 清零梯度
        distribution = model.forward_train({act.KEY: x[rows]})  # 前向得到混合分布
        target = y[rows]  # 批次目标
        nll = -distribution.log_prob(target[:, None].expand(-1, HISTORY, -1))[:, -1].mean()  # 负对数似然（取末帧）
        # 以混合均值作为确定性动作，增加与执行方式一致的回归损失。
        loss = nll / act.ACTION_SIZE + act.weighted_error(distribution.mean[:, -1], target)  # 总损失
        loss.backward()  # 反向传播
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)  # 梯度裁剪
        optimizer.step()  # 更新参数
        if t in (1, args.updates) or t % 250 == 0:  # 定期或首末评估
            model.eval()  # 评估模式
            with torch.inference_mode():  # 推理模式
                predicted = torch.cat([model.forward_train({act.KEY: b}).mean[:, -1] for b in val_x.split(128)])  # 分批验证预测
                metric = action_errors(predicted * scale + center, val_y)  # 反归一化后算误差
            score = metric["wrist_mae_m"] / 0.02 + metric["hand_mae_rad"] / 0.2  # 综合选择分数
            metric.update(updates=t, loss=loss.item(), selection_metric=score)  # 补充指标
            report["metrics"].append(metric)  # 追加指标
            report["elapsed_s"] = perf_counter() - start  # 记录耗时
            if score < best:  # 更优则保存
                best = score  # 更新最优
                report["selected_update"] = t  # 记录选择步数
                torch.save({"model": model.state_dict(), "center": center, "scale": scale,  # 保存模型与统计量
                            "updates": t, "labels_sha256": digest, "train_seeds": train_seeds,  # 步数、哈希、训练种子
                            "validation_seeds": val_seeds}, args.output / "bc-t.pt")  # 保存到 bc-t.pt
            act.write_json(args.output / "training.json", report)  # 写训练日志
            print(f"训练 {t}/{args.updates}，验证腕部 {metric['wrist_mae_m'] * 1000:.3f} 毫米，"  # 打印腕部误差
                  f"手指 {metric['hand_mae_rad']:.5f} 弧度", flush=True)  # 打印手指误差


def load_models(args, device):
    models = {}  # 模型字典
    checkpoints = {"BC-T": args.bc_t, "ACT": args.act}  # 权重路径映射
    for name, make in (("BC-T", make_actor), ("ACT", act.make_actor)):  # 逐方法加载
        weights = torch.load(checkpoints[name], map_location=device, weights_only=True)  # 加载权重
        model = make().to(device).eval()  # 构建并评估模式
        model.load_state_dict(weights["model"])  # 加载参数
        models[name] = (model, weights)  # 存入字典
    bc, reference = (models[name][1] for name in METHODS)  # 取两份权重字典
    for key in ("train_seeds", "validation_seeds", "labels_sha256"):  # 校验数据一致性
        if bc[key] != reference[key]:  # 不一致
            raise ValueError(f"两份权重的实验数据记录不一致：{key}")  # 报错
    if set(PAIRED_SEEDS) & set(bc["train_seeds"] + bc["validation_seeds"]):  # 配对种子与训练重叠
        raise ValueError("配对评估场景与训练或验证数据重叠。")  # 报错
    return models  # 返回模型字典


@torch.inference_mode()  # 推理模式装饰器
def predict_episode(name, model, weights, class_id, device):
    if name == "ACT":  # ACT 方法
        return act.predict_episode(model, class_id, device, weights["scale"], weights["center"],  # 调用 ACT 预测
                                   smooth_actions=True)  # 使用平滑
    features = torch.stack([act.feature(class_id, *row, device=device) for row in act.SCHEDULE])  # 输入特征序列
    normalized = model.forward_train({act.KEY: history_windows(features)}).mean[:, -1]  # BC-T 前向取混合均值末帧
    return act.smooth_prediction(normalized * weights["scale"] + weights["center"])  # 反归一化并平滑


@torch.inference_mode()  # 推理模式装饰器
def validation_errors(models, label_path, device):
    if file_hash(label_path) != models["ACT"][1]["labels_sha256"]:  # 标签与记录不一致
        raise ValueError("离线验证标签与训练记录不一致。")  # 报错
    with np.load(label_path, allow_pickle=False) as data:  # 加载标签
        mask = np.isin(data["seeds"], models["ACT"][1]["validation_seeds"])  # 验证掩码
        x = torch.as_tensor(data["inputs"][mask], device=device)  # 验证输入
        y = torch.as_tensor(data["targets"][mask, :, 0], device=device)  # 验证目标
    result = {}  # 结果字典
    for name, (model, weights) in models.items():  # 逐方法计算
        if name == "ACT":  # ACT 方法
            predicted = model({act.KEY: x.flatten(0, 1)[:, None]})[:, 0]  # 前向
        else:  # BC-T 方法
            predicted = model.forward_train({act.KEY: history_windows(x).flatten(0, 1)}).mean[:, -1]  # 前向取混合均值
        result[name] = action_errors(predicted * weights["scale"] + weights["center"], y.flatten(0, 1))  # 计算误差
    return result  # 返回误差


def evaluate(args):
    torch.set_num_threads(2)  # 限制线程数
    args.output.mkdir(parents=True, exist_ok=False)  # 创建输出目录
    env = act.make_env(device=args.device)  # 创建环境
    try:  # 评估流程
        camera = env.camera_sys.get_camera(act.CAMERA_NAME)  # 获取相机
        models = load_models(args, env.device)  # 加载模型
        predictions = {  # 逐方法逐类预测
            name: [predict_episode(name, model, weights, i, env.device) for i in range(len(act.CLASSES))]  # 各类预测
            for name, (model, weights) in models.items()  # 遍历方法
        }
        report = {  # 组装报告
            "seeds": PAIRED_SEEDS, "classes": [c.label for c in act.CLASSES], "device": str(env.device),  # 种子、类别、设备
            "checkpoint_hashes": {"BC-T": file_hash(args.bc_t), "ACT": file_hash(args.act)},  # 权重哈希
            "camera_resolution": list(camera.res), "lift_threshold_m": act.LIFT_HEIGHT_M,  # 相机分辨率与抬升阈值
            "hold_steps": act.HOLD_STEPS, "control_hz": 20,  # 保持步数与控制频率
            "offline_validation": validation_errors(models, args.labels, env.device), "episodes": [],  # 离线验证与回合列表
        }
        for seed in PAIRED_SEEDS:  # 遍历种子
            for class_id, spec in enumerate(act.CLASSES):  # 遍历类别
                for name in METHODS:  # 遍历方法
                    result = act.evaluate_episode(env, camera, predictions[name][class_id], seed, class_id)  # 评估
                    result.update(method=name, seed=seed, class_id=class_id)  # 补充元数据
                    act.write_json(args.output / f"{name}-seed-{seed}-class-{class_id}.json", result)  # 写单回合 JSON
                    report["episodes"].append({k: v for k, v in result.items() if not isinstance(v, list)})  # 追加标量结果
                    act.write_json(args.output / "summary.json", report)  # 写摘要
                    print(name, seed, spec.label, "通过" if result["success"] else "未通过",  # 打印结果
                          "保持步数", result.get("final_hold_steps", 0), flush=True)  # 保持步数
        report["results"] = {  # 汇总各类成功数
            name: {"by_class": [  # 逐类成功数
                sum(r["success"] for r in report["episodes"] if r["method"] == name and r["class_id"] == i)  # 统计成功
                for i in range(len(act.CLASSES))  # 遍历类别
            ]} for name in METHODS  # 遍历方法
        }
        for metrics in report["results"].values():  # 逐方法
            metrics["total"] = sum(metrics["by_class"])  # 计算总成功数
        act.write_json(args.output / "summary.json", report)  # 写最终摘要
    finally:  # 无论成功失败
        env.close()  # 关闭环境


def checkpoint_arguments(parser):
    parser.add_argument("--act", type=Path, default=DEFAULT_ACT)  # ACT 权重参数
    parser.add_argument("--bc-t", type=Path, required=True)  # BC-T 权重参数
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)  # 设备参数
    parser.add_argument("--output", type=Path, required=True)  # 输出目录参数


def main():
    parser = argparse.ArgumentParser(description=__doc__)  # 参数解析器
    commands = parser.add_subparsers(dest="command", required=True)  # 子命令
    train_parser = commands.add_parser("train")  # train 子命令
    train_parser.add_argument("--act", type=Path, default=DEFAULT_ACT)  # ACT 权重
    train_parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)  # 标签路径
    train_parser.add_argument("--device", choices=("cpu", "cuda"), required=True)  # 设备
    train_parser.add_argument("--output", type=Path, required=True)  # 输出目录
    train_parser.add_argument("--batch", type=int, default=128)  # 批次大小
    train_parser.add_argument("--updates", type=int, default=3500)  # 更新次数
    train_parser.add_argument("--lr", type=float, default=0.001)  # 学习率
    train_parser.set_defaults(run=train)  # 绑定 train
    eval_parser = commands.add_parser("evaluate")  # evaluate 子命令
    checkpoint_arguments(eval_parser)  # 复用权重参数
    eval_parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)  # 标签路径
    eval_parser.set_defaults(run=evaluate)  # 绑定 evaluate
    args = parser.parse_args()  # 解析参数
    args.run(args)  # 执行对应子命令


if __name__ == "__main__":  # 作为主程序执行
    main()  # 调用主函数
