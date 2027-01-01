"""训练目标相对坐标 BC，并在同一批九物体场景配对比较三种策略。"""  # 中文释义：训练目标相对坐标 BC，并在同一批九物体场景配对比较三种策略。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import csv  # CSV 表格读写
import json  # JSON 读写
from pathlib import Path  # 文件路径操作
from time import perf_counter  # 高精度计时器

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算
from torch import nn  # 神经网络模块

from scripts import sorting_pick_place as sorting  # 导入排序抓取放置脚本
from scripts import train_sorting_act as act  # 导入 ACT 训练脚本
from scripts import train_sorting_bc_t as bct  # 导入 BC-T 训练脚本

METHODS = ("BC", "BC-T", "ACT")  # 三种待比较策略名
EVALUATION_SEEDS = (211, 212, 213, 214, 215)  # 默认配对评估场景种子
WIDTH = 128  # BC 网络隐藏层宽度
UPDATES = 3500  # BC 训练更新步数
BATCH = 128  # 训练批大小


def make_bc():  # 构建目标相对坐标 BC 网络
    return nn.Sequential(  # 以顺序容器组合各层
        nn.Linear(act.INPUT_SIZE, WIDTH), nn.GELU(),  # 输入层与 GELU 激活
        nn.Linear(WIDTH, WIDTH), nn.GELU(),  # 第一隐藏层与 GELU 激活
        nn.Linear(WIDTH, WIDTH), nn.GELU(),  # 第二隐藏层与 GELU 激活
        nn.Linear(WIDTH, act.ACTION_SIZE),  # 输出层映射到动作维度
    )  # 结束顺序网络构造


def train_bc(args):  # 训练 BC 基准模型
    torch.manual_seed(0)  # 固定随机种子
    torch.set_num_threads(2)  # 限制 PyTorch 线程数
    device = torch.device(args.device)  # 解析计算设备
    torch.set_float32_matmul_precision("high")  # 提高矩阵乘法精度
    baseline = torch.load(args.act, map_location="cpu", weights_only=True)  # 加载 ACT 基准权重
    label_hash = bct.file_hash(args.labels)  # 计算标签文件哈希
    if label_hash != baseline["labels_sha256"]:  # 哈希与记录不一致
        raise ValueError("数据标签与 ACT 权重记录不一致。")  # 抛出错误
    with np.load(args.labels, allow_pickle=False) as data:  # 安全加载标签数据
        train_mask = np.isin(data["seeds"], baseline["train_seeds"])  # 训练场景掩码
        validation_mask = np.isin(data["seeds"], baseline["validation_seeds"])  # 验证场景掩码
        if (train_mask & validation_mask).any() or not (train_mask | validation_mask).all():  # 检查重叠与遗漏
            raise ValueError("标签有重叠或未划分的场景。")  # 抛出错误
        x = torch.as_tensor(data["inputs"][train_mask], device=device).flatten(0, 1)  # 训练输入张量
        y = torch.as_tensor(data["targets"][train_mask, :, 0], device=device).flatten(0, 1)  # 训练目标张量
        vx = torch.as_tensor(data["inputs"][validation_mask], device=device).flatten(0, 1)  # 验证输入张量
        vy = torch.as_tensor(data["targets"][validation_mask, :, 0], device=device).flatten(0, 1)  # 验证目标张量
    if (len(x), len(vx)) != (baseline["train_anchors"], baseline["validation_anchors"]):  # 检查步数一致
        raise ValueError("训练及验证步数与 ACT 记录不一致。")  # 抛出错误
    center, scale = (baseline[k].to(device) for k in ("center", "scale"))  # 取归一化中心与尺度
    y = (y - center) / scale  # 归一化训练目标
    model = make_bc().to(device)  # 构建并搬移模型到设备
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)  # 创建优化器
    args.output.mkdir(parents=True, exist_ok=False)  # 创建输出目录且不可已存在
    metadata = {key: baseline[key] for key in ("labels_sha256", "train_seeds", "validation_seeds",  # 构建元数据字典
                                               "train_anchors", "validation_anchors")}  # 复制基准元数据
    report = {**metadata, "method": "BC", "device": args.device, "batch": BATCH, "updates": UPDATES,  # 初始化报告字典
              "parameters": sum(p.numel() for p in model.parameters()), "metrics": []}  # 初始化训练报告
    best = float("inf")  # 最优选择指标初始为无穷
    start = perf_counter()  # 记录计时起点
    for update in range(1, UPDATES + 1):  # 训练更新循环
        rows = torch.randint(len(x), (BATCH,), device=device)  # 随机采样批索引
        optimizer.zero_grad(set_to_none=True)  # 清零梯度
        loss = act.weighted_error(model(x[rows]), y[rows])  # 计算加权误差损失
        loss.backward()  # 反向传播
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)  # 梯度裁剪
        optimizer.step()  # 更新参数
        if update == 1 or update % 250 == 0:  # 定期评估
            with torch.inference_mode():  # 关闭梯度推理
                metrics = bct.action_errors(model(vx) * scale + center, vy)  # 计算验证误差
            score = metrics["wrist_mae_m"] / 0.02 + metrics["hand_mae_rad"] / 0.2  # 组合选择指标
            report["metrics"].append({**metrics, "update": update, "loss": loss.item(), "selection_metric": score})  # 记录指标
            if score < best:  # 指标更优
                best = score  # 更新最优指标
                report["selected_update"] = update  # 记录选中更新步
                torch.save({**metadata, "model": model.state_dict(), "center": center, "scale": scale,  # 保存检查点数据
                            "updates": update}, args.output / "bc.pt")  # 保存检查点
            report["elapsed_s"] = perf_counter() - start  # 记录耗时
            act.write_json(args.output / "training.json", report)  # 写出训练报告
            print(f"BC 训练 {update}/{UPDATES}，腕部误差 {metrics['wrist_mae_m'] * 1000:.3f} 毫米", flush=True)  # 打印进度


@torch.inference_mode()  # 以推理模式运行，关闭梯度
def model_predictions(args, device):  # 生成三种策略的预测
    checkpoints = {"BC": args.bc, "BC-T": args.bc_t, "ACT": args.act}  # 各策略检查点路径
    builders = {"BC": make_bc, "BC-T": bct.make_actor, "ACT": act.make_actor}  # 各策略网络构造函数
    models = {}  # 已加载模型字典
    for name in METHODS:  # 遍历三种策略
        weights = torch.load(checkpoints[name], map_location=device, weights_only=True)  # 加载权重
        model = builders[name]().to(device).eval()  # 构建网络并切换评估模式
        model.load_state_dict(weights["model"])  # 载入模型参数
        models[name] = (model, weights)  # 保存模型与权重
    reference = models["ACT"][1]  # 以 ACT 权重为基准
    for _, weights in models.values():  # 遍历所有权重
        for key in ("labels_sha256", "train_seeds", "validation_seeds"):  # 检查数据划分一致
            if weights[key] != reference[key]:  # 不一致
                raise ValueError(f"策略训练或验证数据不一致：{key}")  # 抛出错误
        for key in ("center", "scale"):  # 检查归一化参数
            torch.testing.assert_close(weights[key], reference[key], rtol=0, atol=0)  # 严格断言相等
    if bct.file_hash(args.labels) != reference["labels_sha256"]:  # 标签文件一致性
        raise ValueError("离线验证标签与模型权重记录不一致。")  # 抛出错误
    if set(args.seeds) & set(reference["train_seeds"] + reference["validation_seeds"]):  # 场景不能重合
        raise ValueError("配对场景与训练、验证场景重合。")  # 抛出错误
    offline = bct.validation_errors({name: models[name] for name in METHODS[1:]}, args.labels, device)  # 离线验证 BC-T 与 ACT
    model, weights = models["BC"]  # 取出 BC 模型与权重
    with np.load(args.labels, allow_pickle=False) as data:  # 加载标签数据
        mask = np.isin(data["seeds"], reference["validation_seeds"])  # 验证场景掩码
        x = torch.as_tensor(data["inputs"][mask], device=device).flatten(0, 1)  # 验证输入
        y = torch.as_tensor(data["targets"][mask, :, 0], device=device).flatten(0, 1)  # 验证目标
    offline["BC"] = bct.action_errors(model(x) * weights["scale"] + weights["center"], y)  # 计算 BC 离线误差
    predictions = {name: [bct.predict_episode(name, *models[name], i, device)  # 逐类别生成预测
                          for i in range(len(sorting.CLASSES))] for name in METHODS[1:]}  # 生成 BC-T 与 ACT 预测
    predictions["BC"] = []  # 初始化 BC 预测列表
    for class_id in range(len(sorting.CLASSES)):  # 遍历每个类别
        inputs = torch.stack([act.feature(class_id, *row, device=device) for row in act.SCHEDULE])  # 构造特征序列
        predictions["BC"].append(act.smooth_prediction(model(inputs) * weights["scale"] + weights["center"]))  # 生成平滑 BC 预测
    metadata = {  # 汇总元数据
        "checkpoint_hashes": {name: bct.file_hash(path) for name, path in checkpoints.items()},  # 检查点哈希
        "selected_updates": {name: weights["updates"] for name, (_, weights) in models.items()},  # 选中更新步
        "parameters": {name: sum(p.numel() for p in model.parameters()) for name, (model, _) in models.items()},  # 参数量
        "labels_sha256": reference["labels_sha256"], "offline_validation": offline,  # 标签哈希与离线验证
    }  # 结束元数据字典
    return predictions, metadata  # 返回预测与元数据


def write_table(output, report):  # 写出比较表 CSV
    columns = ("方法", "抓取通过", "终场放置", "完整场景", *report["classes"], "累计控制步", "腕部误差毫米", "手指误差弧度")  # 表头列名
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:  # 打开 CSV 文件
        writer = csv.writer(stream)  # 创建 CSV 写入器
        writer.writerow(columns)  # 写入表头
        for name in METHODS:  # 遍历三种策略
            row = report["results"][name]  # 取该策略汇总结果
            errors = report["offline_validation"][name]  # 取离线误差
            writer.writerow((name, row["grasped_objects"], row["placements"], row["complete_scenes"],  # 写入结果行
                             *row["placements_by_class"], row["steps"], errors["wrist_mae_m"] * 1000,  # 展开分类放置与误差
                             errors["hand_mae_rad"]))  # 写入该策略一行


def evaluate(args):  # 运行配对评估
    torch.set_num_threads(2)  # 限制线程数
    if len(args.seeds) != len(set(args.seeds)):  # 种子不得重复
        raise ValueError("配对场景种子不可重复。")  # 抛出错误
    if args.max_rollouts is not None and args.max_rollouts < 1:  # 回合上限须为正
        raise ValueError("每次运行的回合上限必须为正数。")  # 抛出错误
    args.output.mkdir(parents=True, exist_ok=args.resume)  # 创建输出目录（支持续跑）
    summary_path = args.output / "summary.json"  # 汇总文件路径
    env = act.make_env(device=args.device, task="sorting_pick_place")  # 创建排序环境
    try:  # 确保环境最终关闭
        predictions, metadata = model_predictions(args, env.device)  # 生成预测与元数据
        configuration = {  # 汇总实验配置
            **metadata, "seeds": args.seeds, "methods": METHODS, "control_hz": 20,  # 元数据与种子等
            "classes": [spec.label for spec in sorting.CLASSES], "expected_objects": len(env.objects),  # 类别与物体数
            "instances_per_class": env.instances_per_class, "target_extents_m": env.target_extents,  # 每类实例与目标尺寸
            "table_z_m": env.table_z, "device": str(env.device),  # 桌面高度与设备
        }  # 结束配置字典
        if args.resume and summary_path.is_file():  # 续跑且已有汇总
            report = json.loads(summary_path.read_text(encoding="utf-8"))  # 读取已有报告
            for key, value in configuration.items():  # 逐项校验配置一致
                if report[key] != (list(value) if isinstance(value, tuple) else value):  # 不一致
                    raise ValueError(f"续跑配置与已记录实验不一致：{key}")  # 抛出错误
        else:  # 全新运行
            report = {**configuration, "episodes": [], "paired_layouts": []}  # 初始化报告
        completed = {(row["seed"], row["method"]) for row in report["episodes"]}  # 已完成回合集合
        layouts = {row["seed"]: row for row in report["paired_layouts"]}  # 已记录布局
        executed = 0  # 本次执行回合计数
        for seed in args.seeds:  # 遍历配对种子
            for name in METHODS:  # 遍历三种策略
                if (seed, name) in completed:  # 已完成则跳过
                    continue  # 继续下一项
                if args.max_rollouts is not None and executed >= args.max_rollouts:  # 达到本次上限
                    return  # 提前返回
                layout = layouts.get(seed)  # 取该种子已有布局
                sorter = sorting.Sorter(env, predictions[name], seed,  # 创建排序器
                                        layout_seed=layout["layout_seed"] if layout else None)  # 创建排序器
                print(f"{name} 开始场景 {seed}，开局尝试 {len(sorter.opening_samples)} 次", flush=True)  # 打印开始信息
                overview = args.output / f"seed-{seed}-opening.png" if name == METHODS[0] else None  # 仅首个策略存开局图
                if layout is None:  # 尚无布局记录
                    layout = {"seed": seed, "layout_seed": sorter.layout_seed,  # 构造布局记录
                              "positions_m": sorter.initial_positions, "samples": sorter.opening_samples}  # 记录布局
                    layouts[seed] = layout  # 存入布局字典
                    report["paired_layouts"].append(layout)  # 追加到报告
                else:  # 已有布局
                    np.testing.assert_allclose(sorter.initial_positions, layout["positions_m"], rtol=0, atol=1e-5)  # 断言初始位置一致
                    if sorter.opening_samples != layout["samples"][-1:]:  # 开局识别数须一致
                        raise ValueError("同一布局的开局识别数量不一致。")  # 抛出错误
                result = sorter.run(overview=overview)  # 运行一轮分类
                act.write_json(args.output / f"{name}-seed-{seed}.json", result)  # 保存单轮结果
                row = {"method": name, **sorting.summarize_run(seed, result)}  # 构造回合汇总行
                report["episodes"].append(row)  # 追加回合记录
                act.write_json(summary_path, report)  # 写回汇总
                executed += 1  # 执行计数加一
                print(f"{name} 完成场景 {seed}，抓取 {row['grasped_objects']}，放置 {row['placements']}", flush=True)  # 打印完成信息
        results = {}  # 初始化结果汇总
        for name in METHODS:  # 遍历三种策略
            runs = [r for r in report["episodes"] if r["method"] == name]  # 筛选该策略回合
            totals = {key: sum(r[key] for r in runs) for key in ("grasped_objects", "placements", "steps", "attempts")}  # 累计各项指标
            results[name] = {**totals, "complete_scenes": sum(r["success"] for r in runs),  # 汇总完整场景数
                             "placements_by_class": [sum(r["placements_by_class"][i] for r in runs)  # 汇总分类放置
                                                     for i in range(len(sorting.CLASSES))]}  # 完整场景与分类放置
        report["results"] = results  # 写入结果汇总
        write_table(args.output, report)  # 写出比较表
        act.write_json(summary_path, report)  # 写出汇总 JSON
    finally:  # 无论成败
        env.close()  # 关闭环境


def main():  # 脚本主入口
    parser = argparse.ArgumentParser(description=__doc__)  # 以模块文档作为说明
    sub = parser.add_subparsers(dest="command", required=True)  # 创建必需子命令
    for name, run in (("train-bc", train_bc), ("evaluate", evaluate)):  # 注册两个子命令
        command = sub.add_parser(name)  # 添加子命令解析器
        command.set_defaults(run=run)  # 绑定运行函数
        command.add_argument("--labels", type=Path, default=bct.DEFAULT_LABELS)  # 标签文件参数
        command.add_argument("--act", type=Path, default=bct.DEFAULT_ACT)  # ACT 权重参数
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")  # 计算设备参数
        command.add_argument("--output", type=Path, required=True)  # 输出目录参数
        if name == "evaluate":  # 仅评估子命令
            command.add_argument("--bc", type=Path, required=True)  # BC 权重参数
            command.add_argument("--bc-t", type=Path, default=sorting.CHECKPOINT)  # BC-T 权重参数
            command.add_argument("--seeds", nargs="+", type=int, default=EVALUATION_SEEDS)  # 场景种子参数
            command.add_argument("--resume", action="store_true", help="从已完成的配对回合继续")  # 续跑开关
            command.add_argument("--max-rollouts", type=int, help="本次进程最多运行的回合数")  # 回合上限
    args = parser.parse_args()  # 解析命令行
    args.run(args)  # 调用对应子命令


if __name__ == "__main__":  # 作为脚本直接执行
    main()  # 运行主入口
