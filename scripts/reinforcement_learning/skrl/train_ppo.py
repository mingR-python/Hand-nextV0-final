"""Compatibility entrypoint for PPO training."""  # 模块文档字符串：PPO 训练的兼容入口点

from __future__ import annotations  # 启用延迟求值的类型注解

import sys  # 导入 sys 模块，用于修改模块搜索路径
from pathlib import Path  # 导入 Path 类，用于解析文件路径

try:  # 尝试按包结构导入共享训练器
    from scripts.reinforcement_learning.skrl.train import build_parser, train  # 从包的绝对路径导入 build_parser 与 train
except ModuleNotFoundError as exc:  # 捕获模块未找到异常
    if exc.name not in {"scripts", "scripts.reinforcement_learning"}:  # 如果异常不是包路径导致的
        raise  # 重新抛出异常（非预期错误）
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # 将本文件所在目录加入 sys.path，便于直接运行
    from train import build_parser, train  # 从同目录 train 模块导入 build_parser 与 train


def main() -> None:  # 定义主函数
    """Run PPO training with the shared SKRL trainer."""  # 函数文档字符串：用共享 SKRL 训练器运行 PPO 训练
    parser = build_parser()  # 构建命令行参数解析器
    parser.set_defaults(algo="ppo")  # 把算法默认值固定为 ppo
    args = parser.parse_args()  # 解析命令行参数
    train(  # 调用共享训练函数开始训练
        algo="ppo",  # 指定算法为 ppo
        env_name=args.env_name,  # 传入环境名
        num_steps=args.num_steps,  # 传入训练步数
        n_envs=args.n_envs,  # 传入并行环境数
        render_mode=args.render_mode,  # 传入渲染模式
        robot_preset=args.robot_preset,  # 传入机器人预设
        seed=args.seed,  # 传入随机种子
        experiment_dir=args.experiment_dir,  # 传入实验目录
        policy_init=args.policy_init,  # 传入 BC 预训练策略路径
    )


if __name__ == "__main__":  # 仅在作为主程序执行时进入
    main()  # 调用主函数
