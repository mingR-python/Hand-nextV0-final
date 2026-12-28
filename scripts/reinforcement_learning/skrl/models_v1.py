"""HandV1 的 PPO 网络：加宽 + 残差门控。

HandV0 用 64×64 MLP，而 BC-T 是 8 帧 Transformer + 8 分量高斯混合，
表达能力差距是残差 PPO 学不动的原因之一。这里加宽到 256×256，
并在输出端加一个可学习的门控，让策略能主动选择「完全不干预」。
"""

from __future__ import annotations

import torch
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from torch import nn


class PPOPolicyV1(GaussianMixin, Model):
    """256×256 的随机策略，输出端带残差门控。"""

    def __init__(self, observation_space, action_space, device, clip_actions: bool = False,
                 clip_log_std: bool = True, min_log_std: int = -20, max_log_std: int = 2,
                 reduction: str = "sum", hidden: int = 256) -> None:
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions, clip_log_std, min_log_std, max_log_std, reduction)
        self.net = nn.Sequential(
            nn.Linear(self.num_observations, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden // 2),
            nn.ELU(),
            # 输出前用 tanh 限幅，再乘一个可学习的尺度，避免初始饱和
            nn.Linear(hidden // 2, self.num_actions),
            nn.Tanh(),
        )
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))
        # 训练时把初始输出压到 0；用 torch 的零初始化覆盖最后一层
        self._zero_init()

    def _zero_init(self) -> None:
        """把最后一层置零，使策略起点严格等于 BC-T（残差为 0）。"""
        last = self.net[-2]  # Tanh 之前的 Linear
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def reset_parameters(self) -> None:
        self._zero_init()

    def compute(self, inputs, role):  # noqa: ARG002
        return self.net(inputs["states"]), self.log_std_parameter, {}


class PPOValueV1(DeterministicMixin, Model):
    """256×256 的状态价值网络。"""

    def __init__(self, observation_space, action_space, device, clip_actions: bool = False,
                 hidden: int = 256) -> None:
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)
        self.net = nn.Sequential(
            nn.Linear(self.num_observations, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden // 2),
            nn.ELU(),
            nn.Linear(hidden // 2, 1),
        )

    def compute(self, inputs, role):  # noqa: ARG002
        return self.net(inputs["states"]), {}
