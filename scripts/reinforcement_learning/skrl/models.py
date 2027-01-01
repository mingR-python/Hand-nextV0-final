"""SKRL model definitions used by DexSuite training scripts."""  # 模块文档字符串：DexSuite 训练脚本所使用的 SKRL 模型定义

from __future__ import annotations  # 启用延迟求值的类型注解

import torch  # 导入 PyTorch 深度学习库
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model  # 从 skrl 导入确定性、高斯策略混合类与基础模型类
from torch import nn  # 从 torch 导入神经网络模块 nn


class PPOPolicy(GaussianMixin, Model):  # 定义 PPO 策略网络类，继承高斯策略混合类与 skrl 模型基类
    """Small stochastic MLP policy for PPO."""  # 类文档字符串：用于 PPO 的小型随机 MLP 策略

    def __init__(  # 定义初始化方法
        self,
        observation_space,  # 观测空间对象
        action_space,  # 动作空间对象
        device,  # 计算设备（cuda/cpu）
        clip_actions: bool = False,  # 是否裁剪动作到动作空间边界，默认 False
        clip_log_std: bool = True,  # 是否裁剪对数标准差，默认 True
        min_log_std: int = -20,  # 对数标准差下限，默认 -20
        max_log_std: int = 2,  # 对数标准差上限，默认 2
        reduction: str = "sum",  # 损失归约方式，默认 "sum"（求和）
    ) -> None:  # 构造函数无返回值
        """Initialize the policy network."""  # 方法文档字符串：初始化策略网络
        Model.__init__(self, observation_space, action_space, device)  # 调用 skrl 模型基类初始化，记录观测/动作空间与设备
        GaussianMixin.__init__(  # 调用高斯策略混合类初始化
            self,
            clip_actions,  # 传入是否裁剪动作
            clip_log_std,  # 传入是否裁剪对数标准差
            min_log_std,  # 传入对数标准差下限
            max_log_std,  # 传入对数标准差上限
            reduction,  # 传入归约方式
        )
        self.net = nn.Sequential(  # 定义策略网络的主干，使用顺序容器堆叠层
            nn.Linear(self.num_observations, 64),  # 输入观测维度到 64 维的全连接层
            nn.ELU(),  # ELU 激活函数
            nn.Linear(64, 64),  # 64 到 64 维的全连接层
            nn.ELU(),  # ELU 激活函数
            nn.Linear(64, self.num_actions),  # 64 到动作维度的全连接层（输出动作均值）
        )
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))  # 定义可学习的对数标准差参数，初始化为零向量

    def compute(self, inputs, role):  # noqa: ARG002  # 定义前向计算函数（role 参数未使用，忽略 ARG002 警告）
        """Compute mean action and log standard deviation."""  # 方法文档字符串：计算动作均值与对数标准差
        return self.net(inputs["states"]), self.log_std_parameter, {}  # 返回动作均值、对数标准差参数与空字典


class PPOValue(DeterministicMixin, Model):  # 定义 PPO 价值网络类，继承确定性混合类与模型基类
    """State-value MLP for PPO."""  # 类文档字符串：用于 PPO 的状态价值 MLP

    def __init__(  # 定义初始化方法
        self,
        observation_space,  # 观测空间对象
        action_space,  # 动作空间对象
        device,  # 计算设备（cuda/cpu）
        clip_actions: bool = False,  # 是否裁剪动作，默认 False
    ) -> None:  # 构造函数无返回值
        """Initialize the value network."""  # 方法文档字符串：初始化价值网络
        Model.__init__(self, observation_space, action_space, device)  # 调用 skrl 模型基类初始化
        DeterministicMixin.__init__(self, clip_actions)  # 调用确定性混合类初始化
        self.net = nn.Sequential(  # 定义价值网络主干
            nn.Linear(self.num_observations, 64),  # 观测维度到 64 维全连接层
            nn.ELU(),  # ELU 激活函数
            nn.Linear(64, 64),  # 64 到 64 维全连接层
            nn.ELU(),  # ELU 激活函数
            nn.Linear(64, 1),  # 64 到 1 维全连接层（输出单个状态价值）
        )

    def compute(self, inputs, role):  # noqa: ARG002  # 定义前向计算函数（role 参数未使用）
        """Compute state values."""  # 方法文档字符串：计算状态价值
        return self.net(inputs["states"]), {}  # 返回状态价值张量与空字典


class TD3Policy(DeterministicMixin, Model):  # 定义 TD3 策略网络类，继承确定性混合类与模型基类
    """Deterministic actor MLP for TD3."""  # 类文档字符串：用于 TD3 的确定性 Actor MLP

    def __init__(  # 定义初始化方法
        self,
        observation_space,  # 观测空间对象
        action_space,  # 动作空间对象
        device,  # 计算设备（cuda/cpu）
        clip_actions: bool = False,  # 是否裁剪动作，默认 False
    ) -> None:  # 构造函数无返回值
        """Initialize the actor network."""  # 方法文档字符串：初始化 Actor 网络
        Model.__init__(self, observation_space, action_space, device)  # 调用 skrl 模型基类初始化
        DeterministicMixin.__init__(self, clip_actions)  # 调用确定性混合类初始化
        self.net = nn.Sequential(  # 定义 Actor 网络主干
            nn.Linear(self.num_observations, 400),  # 观测维度到 400 维全连接层
            nn.ReLU(),  # ReLU 激活函数
            nn.Linear(400, 300),  # 400 到 300 维全连接层
            nn.ReLU(),  # ReLU 激活函数
            nn.Linear(300, self.num_actions),  # 300 到动作维度全连接层
            nn.Tanh(),  # Tanh 激活函数，将动作限制在 (-1, 1)
        )

    def compute(self, inputs, role):  # noqa: ARG002  # 定义前向计算函数（role 参数未使用）
        """Compute bounded deterministic actions."""  # 方法文档字符串：计算有界的确定性动作
        return self.net(inputs["states"]), {}  # 返回确定性动作张量与空字典


class TD3Value(DeterministicMixin, Model):  # 定义 TD3 价值网络类，继承确定性混合类与模型基类
    """Q-value critic MLP for TD3."""  # 类文档字符串：用于 TD3 的 Q 值 Critic MLP

    def __init__(  # 定义初始化方法
        self,
        observation_space,  # 观测空间对象
        action_space,  # 动作空间对象
        device,  # 计算设备（cuda/cpu）
        clip_actions: bool = False,  # 是否裁剪动作，默认 False
    ) -> None:  # 构造函数无返回值
        """Initialize the critic network."""  # 方法文档字符串：初始化 Critic 网络
        Model.__init__(self, observation_space, action_space, device)  # 调用 skrl 模型基类初始化
        DeterministicMixin.__init__(self, clip_actions)  # 调用确定性混合类初始化
        self.net = nn.Sequential(  # 定义 Critic 网络主干
            nn.Linear(self.num_observations + self.num_actions, 400),  # 观测与动作拼接后维度到 400 维全连接层
            nn.ReLU(),  # ReLU 激活函数
            nn.Linear(400, 300),  # 400 到 300 维全连接层
            nn.ReLU(),  # ReLU 激活函数
            nn.Linear(300, 1),  # 300 到 1 维全连接层（输出单个 Q 值）
        )

    def compute(self, inputs, role):  # noqa: ARG002  # 定义前向计算函数（role 参数未使用）
        """Compute Q-values for state-action pairs."""  # 方法文档字符串：计算状态-动作对的 Q 值
        return self.net(  # 调用 Critic 网络
            torch.cat([inputs["states"], inputs["taken_actions"]], dim=1),  # 将状态与采取的动作沿第 1 维拼接后输入
        ), {}  # 返回 Q 值张量与空字典
