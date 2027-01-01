"""Evaluate PPO checkpoints on centralized DexSuite SKRL environments."""  # 模块文档字符串：在集中式 DexSuite SKRL 环境上评估 PPO 检查点

import argparse  # 导入 argparse，用于解析命令行参数
import sys  # 导入 sys，用于修改模块搜索路径
from pathlib import Path  # 导入 Path，用于处理文件路径

import numpy as np  # 导入 NumPy 数值计算库
import torch  # 导入 PyTorch 深度学习库
from gymnasium import spaces  # 从 gymnasium 导入 spaces，用于定义动作/观测空间
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG  # 导入 PPO 智能体类与默认配置
from skrl.resources.preprocessors.torch import RunningStandardScaler  # 导入运行均值标准差归一化预处理器

try:  # 尝试按包结构导入本地模块
    from scripts.reinforcement_learning.skrl.configs import env_choices  # 从包绝对路径导入 env_choices
    from scripts.reinforcement_learning.skrl.envs import make_skrl_env  # 从包绝对路径导入 make_skrl_env
    from scripts.reinforcement_learning.skrl.models import PPOPolicy, PPOValue  # 从包绝对路径导入 PPO 模型
    from scripts.reinforcement_learning.skrl.utils import (  # 从包绝对路径导入工具函数
        as_action_tensor,  # 动作张量提取函数
        infer_policy_action_dim_from_checkpoint,  # 从检查点推断动作维度函数
        map_actions_tensor,  # 动作维度映射函数
        resolve_checkpoint_path,  # 检查点路径解析函数
    )
except ModuleNotFoundError as exc:  # 捕获模块未找到异常
    if exc.name not in {"scripts", "scripts.reinforcement_learning"}:  # 如果异常不是包路径导致的
        raise  # 重新抛出异常
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # 将本文件所在目录加入 sys.path
    from configs import env_choices  # 从同目录 configs 模块导入 env_choices
    from envs import make_skrl_env  # 从同目录 envs 模块导入 make_skrl_env
    from models import PPOPolicy, PPOValue  # 从同目录 models 模块导入 PPO 模型
    from utils import (  # 从同目录 utils 模块导入工具函数
        as_action_tensor,  # 动作张量提取函数
        infer_policy_action_dim_from_checkpoint,  # 从检查点推断动作维度函数
        map_actions_tensor,  # 动作维度映射函数
        resolve_checkpoint_path,  # 检查点路径解析函数
    )


# ===========================  # 分隔注释：以下为评估部分
# Evaluation
# ===========================


@torch.no_grad()  # 装饰器：在函数执行期间关闭梯度计算，节省内存
def evaluate(  # noqa: PLR0915  # 定义评估函数（函数较长，忽略 PLR0915 复杂度警告）
    checkpoint: str,  # 检查点文件或目录路径
    env_name: str = "reach",  # 环境名，默认 reach
    n_envs: int = 64,  # 并行环境数，默认 64
    episodes: int = 256,  # 评估的总回合数，默认 256
    render_mode: str | None = None,  # 渲染模式，默认 None
    robot_preset: str | None = None,  # 机器人预设，默认 None
    action_map: str = "auto",  # 动作维度映射模式，默认 auto（"auto" | "trim_last" | "pad_zero_last" | "none"）
    seed: int | None = None,  # 随机种子，默认 None
) -> tuple[float, int, int]:  # 返回成功率、成功次数与总回合数
    """Run evaluation and return (success_rate, successes, total_episodes)."""  # 函数文档字符串：运行评估并返回成功率、成功次数与总回合数
    if seed is not None:  # 如果指定了随机种子
        torch.manual_seed(seed)  # 设置 torch 随机种子

    ckpt_path = resolve_checkpoint_path(checkpoint)  # 解析出具体检查点文件路径
    ckpt_actions = infer_policy_action_dim_from_checkpoint(ckpt_path)  # 从检查点推断策略动作维度

    env = make_skrl_env(  # 构建并包装环境
        env_name,  # 环境名
        n_envs=n_envs,  # 并行环境数
        render_mode=render_mode,  # 渲染模式
        robot_preset=robot_preset,  # 机器人预设
    )
    obs, _ = env.reset()  # 重置环境，得到初始观测
    device = env.device  # 取环境所在设备

    env_actions = int(env.action_space.shape[-1])  # 取环境动作空间维度

    # ---- Agent action space (prefer to match env; map only if needed) ----  # 注释：智能体动作空间（优先匹配环境；仅在需要时映射）
    agent_action_dim = (  # 确定智能体动作维度
        ckpt_actions  # 若检查点维度非空且与环境不同，则使用检查点维度
        if (ckpt_actions is not None and ckpt_actions != env_actions)  # 条件：检查点维度非空且与环境不同
        else env_actions  # 否则使用环境动作维度
    )
    agent_action_space = spaces.Box(  # 定义智能体动作空间为 Box
        low=np.full((agent_action_dim,), -1.0, dtype=np.float32),  # 下界为全 -1 的 float32 数组
        high=np.full((agent_action_dim,), 1.0, dtype=np.float32),  # 上界为全 1 的 float32 数组
        shape=(agent_action_dim,),  # 形状为动作维度
        dtype=np.float32,  # float32 类型
    )

    # Models & agent config (preprocessors as in training)  # 注释：模型与智能体配置（预处理器与训练时一致）
    models = {  # 定义模型字典
        "policy": PPOPolicy(  # 策略模型
            env.observation_space,  # 使用环境观测空间
            agent_action_space,  # 使用智能体动作空间
            device,  # 使用设备
            clip_actions=True,  # 裁剪动作
        ),
        "value": PPOValue(env.observation_space, agent_action_space, device),  # 价值模型
    }
    agent_cfg = PPO_DEFAULT_CONFIG.copy()  # 复制 PPO 默认配置
    agent_cfg["mixed_precision"] = True  # 启用混合精度（评估时无害，与训练环境保持一致）
    agent_cfg["state_preprocessor"] = RunningStandardScaler  # 状态预处理器
    agent_cfg["state_preprocessor_kwargs"] = {  # 状态预处理器参数
        "size": env.observation_space,  # 尺寸为观测空间
        "device": device,  # 设备
    }
    agent_cfg["value_preprocessor"] = RunningStandardScaler  # 价值预处理器
    agent_cfg["value_preprocessor_kwargs"] = {"size": 1, "device": device}  # 价值预处理器参数

    agent = PPO(  # 构建 PPO 智能体
        models=models,  # 模型字典
        memory=None,  # 评估不需要经验回放记忆
        cfg=agent_cfg,  # 配置
        observation_space=env.observation_space,  # 观测空间
        action_space=agent_action_space,  # 动作空间
        device=device,  # 设备
    )
    agent.init()  # 初始化智能体

    print(f"[eval] Loading checkpoint: {ckpt_path}")  # 打印加载检查点的提示
    agent.load(ckpt_path)  # 从检查点加载权重
    agent.set_mode("eval")  # 设置智能体为评估模式
    agent.set_running_mode("eval")  # 设置运行模式为评估

    num_envs = int(getattr(env, "num_envs", getattr(env, "n_envs", 1)))  # 取实际并行环境数
    episodes_done = torch.zeros(num_envs, dtype=torch.int64, device=obs.device)  # 记录每个环境已完成的回合数
    successes = torch.zeros(num_envs, dtype=torch.int64, device=obs.device)  # 记录每个环境成功的回合数

    total_steps = 0  # 累计步数计数器
    target_episodes = int(episodes)  # 目标回合总数

    try:  # 开始评估循环
        while int(episodes_done.sum().item()) < target_episodes:  # 只要完成回合数未达到目标
            states_t = obs  # 当前状态即观测（已在 cuda:0 上的张量）
            actions_out = agent.act(states_t, timestep=total_steps, timesteps=10**12)  # 智能体给出动作

            actions_t = as_action_tensor(actions_out, device=obs.device)  # 从输出中提取动作张量

            # Map actions if agent and env dims differ  # 注释：如果智能体与环境动作维度不同则映射动作
            if agent_action_dim != env_actions:  # 如果维度不一致
                actions_t = map_actions_tensor(  # 调用维度映射函数
                    actions_t,  # 待映射动作
                    action_map,  # 映射模式
                    agent_action_dim,  # 源维度
                    env_actions,  # 目标维度
                )

            obs, _reward, terminated, truncated, info = env.step(actions_t)  # 执行一步环境交互

            # dones  # 注释：处理终止标志
            term_t = (  # 归一化终止标志为张量
                terminated  # 若已是张量则直接使用
                if isinstance(terminated, torch.Tensor)  # 判断是否为张量
                else torch.as_tensor(terminated, device=obs.device)  # 否则转为设备上的张量
            )
            trunc_t = (  # 归一化截断标志为张量
                truncated  # 若已是张量则直接使用
                if isinstance(truncated, torch.Tensor)  # 判断是否为张量
                else torch.as_tensor(truncated, device=obs.device)  # 否则转为设备上的张量
            )
            done = term_t.view(num_envs, -1)[:, 0].to(torch.bool) | trunc_t.view(  # 终止或截断任一成立即视为结束
                num_envs,  # 重塑为 (num_envs, -1)
                -1,
            )[:, 0].to(torch.bool)  # 取第一列并转为布尔

            # successes from info (env should populate a per-env bool)  # 注释：从 info 取成功标志（环境应提供每个环境的布尔值）
            success_mask = info.get(  # 从 info 取 success
                "success",  # 键名
                torch.zeros(num_envs, dtype=torch.bool, device=obs.device),  # 缺省为全 False
            )
            if not isinstance(success_mask, torch.Tensor):  # 如果成功标志不是张量
                success_mask = torch.as_tensor(  # 转为张量
                    success_mask,  # 原始成功标志
                    dtype=torch.bool,  # 布尔类型
                    device=obs.device,  # 使用设备
                )

            successes += (success_mask & done).to(torch.int64)  # 仅当成功且回合结束时累计成功数
            episodes_done += done.to(torch.int64)  # 累计完成回合数

            total_steps += 1  # 总步数加 1
    finally:  # 无论是否异常都执行
        env.close()  # 关闭环境

    total_eps = int(episodes_done.sum().item())  # 汇总总完成回合数
    total_succ = int(successes.sum().item())  # 汇总总成功次数
    rate = total_succ / max(1, total_eps)  # 计算成功率（避免除零）

    print(  # 打印评估结果
        f"\n[eval] Episodes: {total_eps}  |  Successes: {total_succ}  |  Success rate: {rate * 100:.2f}%",  # 格式化的回合数、成功数与成功率
    )
    return rate, total_succ, total_eps  # 返回成功率、成功次数与总回合数


def main() -> None:  # 定义主函数
    """Run PPO checkpoint evaluation from CLI arguments."""  # 函数文档字符串：根据命令行参数运行 PPO 检查点评估
    parser = argparse.ArgumentParser(  # 创建解析器
        description="Evaluate a PPO checkpoint on Dexsuite Reach (parallel).",  # 描述：在并行 Dexsuite Reach 上评估 PPO 检查点
    )
    parser.add_argument(  # 添加 --checkpoint 参数
        "--checkpoint",  # 参数名
        type=str,  # 字符串类型
        required=True,  # 必填
        help="Path to .pt or experiment dir with checkpoints/",  # 帮助说明：指向 .pt 文件或含 checkpoints/ 的实验目录
    )
    parser.add_argument(  # 添加 --episodes 参数
        "--episodes",  # 参数名
        type=int,  # 整型
        default=256,  # 默认 256
        help="Total episodes to evaluate (across all envs)",  # 帮助说明：跨所有环境评估的总回合数
    )
    parser.add_argument("--env", dest="env_name", choices=env_choices(), default="reach")  # 添加 --env 参数，存到 env_name
    parser.add_argument("--n_envs", type=int, default=4, help="Number of parallel envs")  # 添加 --n_envs 参数，默认 4
    parser.add_argument(  # 添加 --render_mode 参数
        "--render_mode",  # 参数名
        type=str,  # 字符串类型
        default=None,  # 默认 None
        choices=[None, "human", "rgb_array"],  # 可选值
        help="Render mode",  # 帮助说明：渲染模式
    )

    parser.add_argument(  # 添加 --robot-preset 参数
        "--robot-preset",  # 参数名
        choices=[  # 可选值列表
            "franka_with_gripper_normalized",  # franka 带夹爪归一化
            "legacy_franka_robotiq",  # 旧版 franka + robotiq
            "franka_umi_tactile_joint_position",  # franka + umi 触觉 + 关节位置
            "franka_umi_tactile_abs",  # franka + umi 触觉 + 绝对
        ],
        default=None,  # 默认 None
    )

    # If checkpoint/env action dims differ:  # 注释：当检查点与环境动作维度不同时
    parser.add_argument(  # 添加 --action_map 参数
        "--action_map",  # 参数名
        type=str,  # 字符串类型
        default="auto",  # 默认 auto
        choices=["auto", "trim_last", "pad_zero_last", "none"],  # 可选映射模式
        help="How to adapt checkpoint actions to env dim if they differ",  # 帮助说明：维度不同时如何适配动作
    )

    parser.add_argument("--seed", type=int, default=None, help="Random seed")  # 添加 --seed 参数，默认 None
    args = parser.parse_args()  # 解析命令行参数

    evaluate(  # 调用评估函数
        checkpoint=args.checkpoint,  # 传入检查点
        env_name=args.env_name,  # 传入环境名
        n_envs=args.n_envs,  # 传入并行环境数
        episodes=args.episodes,  # 传入评估回合数
        render_mode=args.render_mode,  # 传入渲染模式
        robot_preset=args.robot_preset,  # 传入机器人预设
        action_map=args.action_map,  # 传入动作映射模式
        seed=args.seed,  # 传入随机种子
    )


if __name__ == "__main__":  # 仅在作为主程序执行时进入
    main()  # 调用主函数
