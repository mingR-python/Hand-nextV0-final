"""Unified SKRL training entrypoint for DexSuite tasks."""  # 模块文档字符串：DexSuite 任务的统一 SKRL 训练入口点

from __future__ import annotations  # 启用延迟求值的类型注解

import argparse  # 导入 argparse，用于解析命令行参数
import copy  # 导入 copy，用于深拷贝配置字典
import sys  # 导入 sys，用于修改模块搜索路径
from pathlib import Path  # 导入 Path，用于解析文件路径

import torch  # 导入 PyTorch，用于加载 BC 预训练权重

from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG  # 导入 PPO 智能体类及其默认配置
from skrl.agents.torch.td3 import TD3, TD3_DEFAULT_CONFIG  # 导入 TD3 智能体类及其默认配置
from skrl.memories.torch import RandomMemory  # 导入随机经验回放记忆
from skrl.resources.noises.torch import GaussianNoise  # 导入高斯噪声（用于探索）
from skrl.resources.preprocessors.torch import RunningStandardScaler  # 导入运行均值标准差归一化预处理器
from skrl.resources.schedulers.torch import KLAdaptiveRL  # 导入基于 KL 散度的自适应学习率调度器
from skrl.trainers.torch import SequentialTrainer  # 导入顺序训练器
from skrl.utils import set_seed  # 导入随机种子设置工具

try:  # 尝试按包结构导入本地配置与模型
    from scripts.reinforcement_learning.skrl.configs import (  # 从包绝对路径导入配置相关
        ALGO_CONFIGS,  # 算法配置字典
        ENV_CONFIGS,  # 环境配置字典
        algo_choices,  # 算法可选列表函数
        env_choices,  # 环境可选列表函数
        validate_env_algo,  # 环境-算法校验函数
    )
    from scripts.reinforcement_learning.skrl.envs import make_skrl_env  # 从包绝对路径导入环境构建函数
    from scripts.reinforcement_learning.skrl.monitor import EpisodeStatsMonitor  # 从包绝对路径导入回合统计监控器
    from scripts.reinforcement_learning.skrl.models import (  # 从包绝对路径导入模型类
        PPOPolicy,  # PPO 策略模型
        PPOValue,  # PPO 价值模型
        TD3Policy,  # TD3 策略模型
        TD3Value,  # TD3 价值模型
    )
except ModuleNotFoundError as exc:  # 捕获模块未找到异常（直接运行脚本时）
    if exc.name not in {"scripts", "scripts.reinforcement_learning"}:  # 如果异常不是包路径导致的
        raise  # 重新抛出异常
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # 将本文件所在目录加入 sys.path
    from configs import (  # 从同目录 configs 模块导入配置相关
        ALGO_CONFIGS,  # 算法配置字典
        ENV_CONFIGS,  # 环境配置字典
        algo_choices,  # 算法可选列表函数
        env_choices,  # 环境可选列表函数
        validate_env_algo,  # 环境-算法校验函数
    )
    from envs import make_skrl_env  # 从同目录 envs 模块导入环境构建函数
    from monitor import EpisodeStatsMonitor  # 从同目录 monitor 模块导入回合统计监控器
    from models import PPOPolicy, PPOValue, TD3Policy, TD3Value  # 从同目录 models 模块导入模型类


def _build_ppo(env, *, device, n_envs: int, experiment_dir: str, policy_init: str | Path | None = None):  # 定义构建 PPO 智能体的函数
    """Build a PPO agent for an already wrapped SKRL env."""  # 函数文档字符串：为已包装的 SKRL 环境构建 PPO 智能体
    rollouts_per_env = 256  # 每个环境每轮收集的 rollout 步数
    memory = RandomMemory(  # 构建随机经验回放记忆
        memory_size=rollouts_per_env,  # 记忆容量为每环境 rollout 步数
        num_envs=n_envs,  # 并行环境数
        device=device,  # 使用指定设备
        replacement=False,  # 不回放采样（无放回）
    )
    models = {  # 定义模型字典
        "policy": PPOPolicy(  # 策略模型
            env.observation_space,  # 使用环境的观测空间
            env.action_space,  # 使用环境的动作空间
            device,  # 使用指定设备
            clip_actions=True,  # 裁剪动作到边界
        ),
        "value": PPOValue(env.observation_space, env.action_space, device),  # 价值模型
    }
    if policy_init is not None:  # 加载行为克隆预训练策略
        state = torch.load(str(policy_init), map_location=device)  # 读取 state_dict
        models["policy"].load_state_dict(state)  # 覆盖策略网络参数
        models["policy"].log_std_parameter.data.fill_(-2.0)  # 小探索噪声，避免 BC 权重里的 std=1
        print(f"[bc] loaded policy init from {policy_init}", flush=True)  # 打印提示

    cfg = copy.deepcopy(PPO_DEFAULT_CONFIG)  # 深拷贝 PPO 默认配置，避免修改全局默认值
    cfg["rollouts"] = rollouts_per_env  # 设置 rollout 步数
    cfg["learning_epochs"] = 8  # 每次更新学习的轮数
    cfg["mini_batches"] = 8  # 小批量数量
    cfg["discount_factor"] = 0.99  # 折扣因子
    cfg["lambda"] = 0.95  # GAE 的 lambda 参数
    cfg["learning_rate"] = 1e-3  # 学习率
    cfg["learning_rate_scheduler"] = KLAdaptiveRL  # 使用 KL 自适应学习率调度器
    cfg["learning_rate_scheduler_kwargs"] = {"kl_threshold": 0.01}  # 调度器的 KL 阈值
    cfg["grad_norm_clip"] = 1.0  # 梯度范数裁剪阈值
    cfg["ratio_clip"] = 0.2  # 重要性采样比裁剪阈值
    cfg["value_clip"] = 0.2  # 价值函数裁剪阈值
    cfg["clip_predicted_values"] = True  # 裁剪预测价值
    cfg["rewards_shaper_scale"] = 1.0  # 奖励整形缩放系数
    cfg["entropy_loss_scale"] = 0.01  # 熵损失缩放系数
    cfg["value_loss_scale"] = 1.0  # 价值损失缩放系数
    cfg["mixed_precision"] = True  # 启用混合精度
    if policy_init is None:  # 无 BC 预热时使用状态归一化
        cfg["state_preprocessor"] = RunningStandardScaler  # 状态预处理器使用运行均值标准差归一化
        cfg["state_preprocessor_kwargs"] = {  # 状态预处理器参数
            "size": env.observation_space,  # 归一化尺寸为观测空间
            "device": device,  # 使用指定设备
        }
    else:  # 有 BC 预热时保持原始观测，避免与预训练分布不一致
        cfg["state_preprocessor"] = None  # 关闭状态归一化
        cfg["state_preprocessor_kwargs"] = {}  # 无参数
    cfg["value_preprocessor"] = RunningStandardScaler  # 价值预处理器使用运行均值标准差归一化
    cfg["value_preprocessor_kwargs"] = {"size": 1, "device": device}  # 价值预处理器参数（尺寸 1）
    cfg["experiment"]["write_interval"] = ALGO_CONFIGS["ppo"].write_interval  # 设置实验日志写入间隔
    cfg["experiment"]["checkpoint_interval"] = ALGO_CONFIGS[  # 设置检查点保存间隔
        "ppo"  # 取 ppo 配置
    ].checkpoint_interval  # 的检查点间隔值
    cfg["experiment"]["directory"] = experiment_dir  # 设置实验输出目录

    return PPO(  # 返回构建好的 PPO 智能体
        models=models,  # 传入模型字典
        memory=memory,  # 传入经验回放记忆
        cfg=cfg,  # 传入配置
        observation_space=env.observation_space,  # 传入观测空间
        action_space=env.action_space,  # 传入动作空间
        device=device,  # 传入设备
    )


def _build_td3(env, *, device, n_envs: int, experiment_dir: str, policy_init: str | Path | None = None):  # 定义构建 TD3 智能体的函数
    """Build a TD3 agent for an already wrapped SKRL env."""  # 函数文档字符串：为已包装的 SKRL 环境构建 TD3 智能体
    memory = RandomMemory(  # 构建随机经验回放记忆
        memory_size=25000,  # 记忆容量为 25000
        num_envs=n_envs,  # 并行环境数
        device=device,  # 使用指定设备
        replacement=False,  # 无放回采样
    )
    models = {  # 定义模型字典
        "policy": TD3Policy(env.observation_space, env.action_space, device),  # 策略模型
        "target_policy": TD3Policy(env.observation_space, env.action_space, device),  # 目标策略模型
        "critic_1": TD3Value(env.observation_space, env.action_space, device),  # 评论家 1
        "critic_2": TD3Value(env.observation_space, env.action_space, device),  # 评论家 2
        "target_critic_1": TD3Value(env.observation_space, env.action_space, device),  # 目标评论家 1
        "target_critic_2": TD3Value(env.observation_space, env.action_space, device),  # 目标评论家 2
    }
    for model in models.values():  # 遍历所有模型
        model.init_parameters(method_name="normal_", mean=0.0, std=0.1)  # 用均值为 0、标准差 0.1 的正态分布初始化参数

    cfg = copy.deepcopy(TD3_DEFAULT_CONFIG)  # 深拷贝 TD3 默认配置
    cfg["exploration"]["noise"] = GaussianNoise(0, 0.1, device=device)  # 设置探索噪声为高斯噪声
    cfg["smooth_regularization_noise"] = GaussianNoise(0, 0.2, device=device)  # 设置目标平滑正则噪声
    cfg["smooth_regularization_clip"] = 0.5  # 设置平滑正则裁剪阈值
    cfg["batch_size"] = 100  # 设置批量大小
    cfg["random_timesteps"] = 100  # 随机探索时间步数
    cfg["learning_starts"] = 100  # 开始学习的时间步
    cfg["experiment"]["write_interval"] = ALGO_CONFIGS["td3"].write_interval  # 设置实验日志写入间隔
    cfg["experiment"]["checkpoint_interval"] = ALGO_CONFIGS[  # 设置检查点保存间隔
        "td3"  # 取 td3 配置
    ].checkpoint_interval  # 的检查点间隔值
    cfg["experiment"]["directory"] = experiment_dir  # 设置实验输出目录

    return TD3(  # 返回构建好的 TD3 智能体
        models=models,  # 传入模型字典
        memory=memory,  # 传入经验回放记忆
        cfg=cfg,  # 传入配置
        observation_space=env.observation_space,  # 传入观测空间
        action_space=env.action_space,  # 传入动作空间
        device=device,  # 传入设备
    )


AGENT_BUILDERS = {  # 定义算法名到构建函数的映射字典
    "ppo": _build_ppo,  # ppo 算法对应 _build_ppo
    "td3": _build_td3,  # td3 算法对应 _build_td3
}


def train(  # 定义统一训练函数
    *,
    algo: str = "ppo",  # 算法名，默认 ppo
    env_name: str = "reach",  # 环境名，默认 reach
    num_steps: int | None = None,  # 训练步数，默认 None（使用算法默认值）
    n_envs: int | None = None,  # 并行环境数，默认 None（使用环境默认值）
    render_mode: str | None = None,  # 渲染模式，默认 None
    robot_preset: str | None = None,  # 机器人预设，默认 None
    seed: int | None = None,  # 随机种子，默认 None
    experiment_dir: str | None = None,  # 实验目录，默认 None
    log_interval: int = 100,  # 日志打印间隔，默认 100
    metrics_window: int = 100,  # 指标滑动窗口大小，默认 100
    console_metrics: bool = True,  # 是否打印控制台指标，默认 True
    policy_init: str | None = None,  # 行为克隆预训练策略路径
) -> None:  # 无返回值
    """Train an SKRL agent on a configured DexSuite environment."""  # 函数文档字符串：在配置好的 DexSuite 环境上训练 SKRL 智能体
    validate_env_algo(env_name, algo)  # 校验该环境是否支持该算法
    algo_cfg = ALGO_CONFIGS[algo]  # 取出算法配置
    env_cfg = ENV_CONFIGS[env_name]  # 取出环境配置
    train_steps = int(num_steps if num_steps is not None else algo_cfg.default_timesteps)  # 确定训练步数
    train_envs = int(n_envs if n_envs is not None else env_cfg.default_n_envs)  # 确定并行环境数

    if seed is None:  # 如果没有指定种子
        set_seed()  # 自动生成随机种子
    else:  # 否则
        set_seed(seed)  # 使用指定种子

    env = make_skrl_env(  # 构建并包装环境
        env_name,  # 传入环境名
        n_envs=train_envs,  # 传入并行环境数
        render_mode=render_mode,  # 传入渲染模式
        robot_preset=robot_preset or env_cfg.default_robot_preset,  # 传入机器人预设（缺省用默认值）
    )
    env = EpisodeStatsMonitor(  # 用回合统计监控器包装环境
        env,  # 被包装环境
        log_interval=log_interval,  # 传入打印间隔
        window_size=metrics_window,  # 传入滑动窗口大小
        print_stats=console_metrics,  # 传入是否打印统计
    )
    env.reset()  # 重置环境
    device = env.device  # 取环境所在设备

    agent = AGENT_BUILDERS[algo](  # 调用对应算法构建函数构建智能体
        env,  # 传入包装后的环境
        device=device,  # 传入设备
        n_envs=train_envs,  # 传入并行环境数
        experiment_dir=experiment_dir or algo_cfg.experiment_dir,  # 传入实验目录（缺省用算法默认值）
        policy_init=policy_init,  # 传入 BC 预训练策略路径
    )
    trainer = SequentialTrainer(  # 构建顺序训练器
        cfg={"timesteps": train_steps, "headless": render_mode != "human"},  # 配置训练步数与是否无头（非 human 渲染即无头）
        env=env,  # 传入环境
        agents=[agent],  # 传入智能体列表
    )
    trainer.train()  # 开始训练


def build_parser() -> argparse.ArgumentParser:  # 定义构建命令行解析器的函数
    """Build the command-line parser."""  # 函数文档字符串：构建命令行参数解析器
    parser = argparse.ArgumentParser(description="Train SKRL agents on DexSuite.")  # 创建解析器并设置描述
    parser.add_argument("--algo", choices=algo_choices(), default="ppo")  # 添加 --algo 参数，可选值为算法列表
    parser.add_argument("--env", dest="env_name", choices=env_choices(), default="reach")  # 添加 --env 参数，存到 env_name
    parser.add_argument("--num-steps", "--num_steps", type=int, default=None)  # 添加 --num-steps 参数
    parser.add_argument("--n-envs", "--n_envs", type=int, default=None)  # 添加 --n-envs 参数
    parser.add_argument(  # 添加 --render-mode 参数
        "--render-mode",  # 参数名
        "--render_mode",  # 别名
        choices=["human", "rgb_array"],  # 可选值为 human 或 rgb_array
        default=None,  # 默认 None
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
    parser.add_argument("--seed", type=int, default=None)  # 添加 --seed 参数
    parser.add_argument("--experiment-dir", default=None)  # 添加 --experiment-dir 参数
    parser.add_argument("--policy-init", default=None, help="BC 预训练策略 state_dict 路径")  # BC 预热权重
    parser.add_argument(  # 添加 --log-interval 参数
        "--log-interval",  # 参数名
        type=int,  # 整型
        default=100,  # 默认 100
        help="Print and track train metrics every N environment steps.",  # 帮助说明：每 N 步打印并跟踪指标
    )
    parser.add_argument(  # 添加 --metrics-window 参数
        "--metrics-window",  # 参数名
        type=int,  # 整型
        default=100,  # 默认 100
        help="Number of completed episodes in the rolling reward/success window.",  # 帮助说明：滑动窗口中的完成回合数
    )
    parser.add_argument(  # 添加 --no-console-metrics 参数
        "--no-console-metrics",  # 参数名
        action="store_true",  # 出现即置 True
        help="Disable periodic console reward/success prints.",  # 帮助说明：禁用周期性控制台打印
    )
    return parser  # 返回解析器


def main() -> None:  # 定义主函数
    """Run training from CLI arguments."""  # 函数文档字符串：根据命令行参数运行训练
    args = build_parser().parse_args()  # 解析命令行参数
    train(  # 调用训练函数
        algo=args.algo,  # 传入算法名
        env_name=args.env_name,  # 传入环境名
        num_steps=args.num_steps,  # 传入训练步数
        n_envs=args.n_envs,  # 传入并行环境数
        render_mode=args.render_mode,  # 传入渲染模式
        robot_preset=args.robot_preset,  # 传入机器人预设
        seed=args.seed,  # 传入随机种子
        experiment_dir=args.experiment_dir,  # 传入实验目录
        log_interval=args.log_interval,  # 传入日志间隔
        metrics_window=args.metrics_window,  # 传入滑动窗口大小
        console_metrics=not args.no_console_metrics,  # 传入是否打印控制台指标（取反）
        policy_init=args.policy_init,  # 传入 BC 预训练策略路径
    )


if __name__ == "__main__":  # 仅在作为主程序执行时进入
    main()  # 调用主函数
