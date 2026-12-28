"""用 BC-T 演示采集 (观测, 关节动作) 对，供行为克隆预热 PPO。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import train_sorting_act as act
from scripts.sorting_pick_place import CHECKPOINT, Sorter, load_predictions


def flat_obs(obs: dict) -> np.ndarray:
    """把排序环境观测压成与 DexsuiteSortingWrapper 一致的展平向量（当前任务 110 维）。"""
    state = obs["state"]  # 取状态字典
    manip, grip, other = state["manipulator"], state["gripper"], state["other"]  # 拆分子字典
    parts = [  # 与包装器保持相同顺序
        manip["qpos"], manip["qvel"], manip["eef_pos"], manip["eef_quat"],  # 机械臂
        grip["qpos"], grip["qvel"], grip["tcp_pos"],  # 手部
        other["sorting_object_pos"], other["sorting_target_pos"],  # 物体与颜色槽
    ]
    values = [torch.as_tensor(part, dtype=torch.float32).reshape(-1).cpu().numpy() for part in parts]  # 逐个展平
    return np.concatenate(values).astype(np.float32)  # 拼接为展平观测


def collect_seed(seed: int, checkpoint: Path, device: str) -> tuple[np.ndarray, np.ndarray]:
    """跑一个 BC-T 成功回合并记录每一步的观测与动作。"""
    env = act.make_env(device=device, task="sorting_shape_color")  # 构建原始分拣环境
    predictions = load_predictions(checkpoint, env.device)  # 加载 BC-T 各类别预测
    sorter = Sorter(env, predictions, seed)  # 创建 BC-T 控制器
    records: list[tuple[np.ndarray, np.ndarray]] = []  # 采集缓冲

    original_step = env.step  # 保存原始 step

    def hooked_step(action, **kwargs):  # 记录步前观测与动作
        obs = env._make_obs(render_cameras=False)  # 当前状态（不渲染相机）
        records.append((flat_obs(obs), torch.as_tensor(action).reshape(-1).cpu().numpy().astype(np.float32)))  # 保存
        return original_step(action, **kwargs)  # 调用原始 step

    env.step = hooked_step  # 安装钩子
    try:
        result = sorter.run()  # 运行完整分拣
    finally:
        env.close()  # 关闭环境
    print(f"seed {seed}: success={result['success']} records={len(records)}", flush=True)
    if not records:
        raise RuntimeError(f"种子 {seed} 没有采集到数据")
    obs = np.stack([item[0] for item in records])  # 观测矩阵
    actions = np.stack([item[1] for item in records])  # 动作矩阵
    return obs, actions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[211, 212, 213])  # 采集种子
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)  # BC-T 权重
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")  # 设备
    parser.add_argument("--output", type=Path, default=Path("outputs/rl/bc_demos/demos.npz"))  # 输出
    args = parser.parse_args()

    all_obs, all_actions = [], []  # 汇总
    for seed in args.seeds:  # 逐种子采集
        obs, actions = collect_seed(seed, args.checkpoint, args.device)  # 采集
        all_obs.append(obs)  # 汇总观测
        all_actions.append(actions)  # 汇总动作
    obs = np.concatenate(all_obs)  # 合并观测
    actions = np.concatenate(all_actions)  # 合并动作
    args.output.parent.mkdir(parents=True, exist_ok=True)  # 创建输出目录
    np.savez_compressed(args.output, observations=obs, actions=actions)  # 保存
    print(f"saved {args.output}: obs={obs.shape} actions={actions.shape}", flush=True)


if __name__ == "__main__":
    main()
