"""Central configuration registry for DexSuite SKRL experiments."""  # 模块文档字符串：DexSuite SKRL 实验的中央配置注册表

from __future__ import annotations  # 启用延迟求值的类型注解

from dataclasses import dataclass  # 导入 dataclass 装饰器，用于定义数据类


@dataclass(frozen=True)  # 使用 dataclass 装饰器并将类设为不可变（frozen，实例属性不可修改）
class EnvConfig:  # 定义一个环境配置数据类
    """Static metadata for a trainable DexSuite environment."""  # 类文档字符串：一个可训练的 DexSuite 环境的静态元数据

    name: str  # 环境名称（注册键）
    task: str  # 对应的 DexSuite 任务名
    wrapper: str  # 使用的包装器名称
    supported_algorithms: tuple[str, ...]  # 该环境支持的算法元组
    default_n_envs: int  # 默认并行环境数量
    default_robot_preset: str  # 默认机器人预设名称
    control_hz: int = 20  # 控制频率（Hz），默认 20
    cameras: None = None  # 相机配置，默认 None（使用默认值）


@dataclass(frozen=True)  # 使用 dataclass 装饰器并将类设为不可变
class AlgoConfig:  # 定义算法配置数据类
    """Default training knobs for an SKRL algorithm."""  # 类文档字符串：SKRL 算法的默认训练参数旋钮

    name: str  # 算法名称
    default_timesteps: int  # 默认训练时间步数
    default_n_envs: int  # 默认并行环境数量
    experiment_dir: str = "runs"  # 实验输出目录，默认 "runs"
    write_interval: int = 200  # 写入日志的间隔（时间步），默认 200
    checkpoint_interval: int = 1000  # 保存检查点的间隔（时间步），默认 1000


ENV_CONFIGS: dict[str, EnvConfig] = {  # 环境配置字典：键为环境名，值为 EnvConfig 实例
    "reach": EnvConfig(  # 定义 "reach" 环境的配置
        name="reach",  # 环境名为 reach
        task="reach",  # 任务名为 reach
        wrapper="reach",  # 使用 reach 包装器
        supported_algorithms=("ppo", "td3"),  # 支持 ppo 和 td3 两种算法
        default_n_envs=64,  # 默认 64 个并行环境
        default_robot_preset="franka_with_gripper_normalized",  # 默认使用 franka 带夹爪的归一化关节位置预设
    ),
    "lift": EnvConfig(  # 定义 "lift" 环境的配置
        name="lift",  # 环境名为 lift
        task="lift",  # 任务名为 lift
        wrapper="lift",  # 使用 lift 包装器
        supported_algorithms=("ppo",),  # 仅支持 ppo 算法
        default_n_envs=256,  # 默认 256 个并行环境
        default_robot_preset="franka_umi_tactile_joint_position",  # 默认使用 franka + umi 触觉 + 关节位置预设
    ),
    "sorting_shape_color": EnvConfig(  # 定义形状×颜色分拣环境的配置
        name="sorting_shape_color",  # 环境名
        task="sorting_shape_color",  # 任务名
        wrapper="sorting_shape_color",  # 使用分拣包装器
        supported_algorithms=("ppo",),  # 目前只接 PPO
        default_n_envs=1,  # 分拣环境目前仅支持单环境
        default_robot_preset="franka_allegro_joint_position",  # Franka + Allegro 关节位置控制
    ),
}

ALGO_CONFIGS: dict[str, AlgoConfig] = {  # 算法配置字典：键为算法名，值为 AlgoConfig 实例
    "ppo": AlgoConfig(  # 定义 ppo 算法的默认配置
        name="ppo",  # 算法名为 ppo
        default_timesteps=100_000,  # 默认训练 10 万时间步
        default_n_envs=64,  # 默认 64 个并行环境
        write_interval=200,  # 每 200 步写一次日志
        checkpoint_interval=1000,  # 每 1000 步保存一次检查点
    ),
    "td3": AlgoConfig(  # 定义 td3 算法的默认配置
        name="td3",  # 算法名为 td3
        default_timesteps=50_000,  # 默认训练 5 万时间步
        default_n_envs=16,  # 默认 16 个并行环境
        write_interval=100,  # 每 100 步写一次日志
        checkpoint_interval=5000,  # 每 5000 步保存一次检查点
    ),
}


def env_choices() -> tuple[str, ...]:  # 定义返回环境名可选列表的函数
    """Return supported environment names for CLI choices."""  # 函数文档字符串：返回 CLI 可选的环境名称
    return tuple(sorted(ENV_CONFIGS))  # 返回按字母排序后的环境名元组


def algo_choices() -> tuple[str, ...]:  # 定义返回算法名可选列表的函数
    """Return supported algorithm names for CLI choices."""  # 函数文档字符串：返回 CLI 可选的算法名称
    return tuple(sorted(ALGO_CONFIGS))  # 返回按字母排序后的算法名元组


def validate_env_algo(env_name: str, algo: str) -> None:  # 定义校验环境与算法组合的函数
    """Raise when an algorithm is not configured for an environment."""  # 函数文档字符串：当算法未配置到某环境时抛出异常
    env_cfg = ENV_CONFIGS[env_name]  # 取出指定环境的环境配置
    if algo not in env_cfg.supported_algorithms:  # 如果该算法不在该环境支持的算法列表中
        supported = ", ".join(env_cfg.supported_algorithms)  # 把支持的算法名用逗号拼接成字符串
        raise ValueError(  # 抛出 ValueError 异常
            f"Algorithm '{algo}' is not configured for '{env_name}'. "  # 错误信息：该算法未为该环境配置
            f"Supported algorithms: {supported}.",  # 错误信息：列出支持的算法
        )
