"""Training-time metric monitoring for SKRL environments."""  # 模块文档字符串：SKRL 环境训练时的指标监控

from __future__ import annotations  # 启用延迟求值的类型注解

import time  # 导入 time 模块，用于计时
from collections import deque  # 导入 deque 双端队列，用于维护滑动窗口
from collections.abc import Sequence  # 导入 Sequence 抽象基类，用于类型标注
from typing import Any  # 导入 Any 类型，用于宽松的类型标注

import torch  # 导入 PyTorch 深度学习库


class EpisodeStatsMonitor:  # 定义回合统计监控器类
    """Track reward, success rate, and episode length for vectorized envs."""  # 类文档字符串：跟踪向量化环境的奖励、成功率与回合长度

    def __init__(  # 定义初始化方法
        self,
        env: Any,  # 被监控的环境对象
        *,
        log_interval: int = 100,  # 打印统计的间隔（步），默认 100
        window_size: int = 100,  # 滑动窗口大小（回合数），默认 100
        print_stats: bool = True,  # 是否打印统计信息，默认 True
    ) -> None:  # 构造函数无返回值
        self._env = env  # 保存被监控的环境
        self._log_interval = max(int(log_interval), 1)  # 记录打印间隔，至少为 1
        self._print_stats = bool(print_stats)  # 记录是否打印统计
        self._episode_returns = torch.zeros(  # 初始化每个环境的当前回合累计奖励张量
            self.num_envs,  # 张量长度为并行环境数
            dtype=torch.float32,  # 数据类型为 float32
            device=self.device,  # 使用环境所在设备
        )
        self._episode_lengths = torch.zeros(  # 初始化每个环境的当前回合长度张量
            self.num_envs,  # 张量长度为并行环境数
            dtype=torch.float32,  # 数据类型为 float32
            device=self.device,  # 使用环境所在设备
        )
        self._recent_returns: deque[float] = deque(maxlen=int(window_size))  # 维护最近回合奖励的滑动窗口队列
        self._recent_successes: deque[float] = deque(maxlen=int(window_size))  # 维护最近回合成功标志的滑动窗口队列
        self._recent_lengths: deque[float] = deque(maxlen=int(window_size))  # 维护最近回合长度的滑动窗口队列
        self._total_episodes = 0  # 累计完成的回合总数
        self._total_successes = 0  # 累计成功回合总数
        self._step_count = 0  # 累计步数计数器
        self._last_print_time = time.perf_counter()  # 记录上一次打印的高精度时间戳

    def __getattr__(self, name: str) -> Any:  # 定义属性转发方法，把未定义属性转发到底层环境
        return getattr(self._env, name)  # 从底层环境取该属性并返回

    @property  # 定义只读属性
    def observation_space(self) -> Any:  # 观测空间属性
        return self._env.observation_space  # 转发底层环境的观测空间

    @property  # 定义只读属性
    def action_space(self) -> Any:  # 动作空间属性
        return self._env.action_space  # 转发底层环境的动作空间

    @property  # 定义只读属性
    def num_envs(self) -> int:  # 并行环境数属性
        return int(getattr(self._env, "num_envs", getattr(self._env, "n_envs", 1)))  # 优先取 num_envs，其次 n_envs，默认 1

    @property  # 定义只读属性
    def num_agents(self) -> int:  # 智能体数量属性
        return int(getattr(self._env, "num_agents", 1))  # 取底层环境的智能体数量，默认 1

    @property  # 定义只读属性
    def device(self) -> torch.device:  # 计算设备属性
        return self._env.device  # 转发底层环境的设备

    def reset(self) -> tuple[torch.Tensor, Any]:  # 定义重置方法
        obs, info = self._env.reset()  # 调用底层环境重置，得到观测与信息
        self._episode_returns.zero_()  # 将累计奖励清零
        self._episode_lengths.zero_()  # 将回合长度清零
        return obs, info  # 返回观测与信息

    def reset_by_idx(  # 定义按索引重置方法
        self,
        env_idx: torch.Tensor | Sequence[int] | None = None,  # 要重置的环境索引，默认 None（全部）
    ) -> tuple[torch.Tensor, Any]:  # 返回观测与信息
        obs, info = self._env.reset_by_idx(env_idx)  # 调用底层环境按索引重置
        if env_idx is None:  # 如果索引为 None，表示重置全部
            self._episode_returns.zero_()  # 全部奖励清零
            self._episode_lengths.zero_()  # 全部长度清零
        else:  # 否则只重置指定行
            idx = torch.as_tensor(env_idx, dtype=torch.long, device=self.device)  # 把索引转为设备上的长整型张量
            self._episode_returns[idx] = 0.0  # 将指定行的累计奖励清零
            self._episode_lengths[idx] = 0.0  # 将指定行的回合长度清零
        return obs, info  # 返回观测与信息

    def step(  # 定义执行一步的方法
        self,
        actions: torch.Tensor,  # 要执行的动作张量
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]:  # 返回观测、奖励、终止、截断与信息
        obs, reward, terminated, truncated, info = self._env.step(actions)  # 调用底层环境执行一步
        self._step_count += 1  # 步数计数器加 1

        reward_1d = torch.as_tensor(  # 把奖励转为张量
            reward,  # 原始奖励
            dtype=torch.float32,  # float32 类型
            device=self.device,  # 使用环境设备
        ).reshape(self.num_envs, -1)[:, 0]  # 重塑为 (num_envs, -1) 并取第一列得到一维奖励
        terminated_1d = torch.as_tensor(  # 把终止标志转为张量
            terminated,  # 原始终止标志
            dtype=torch.bool,  # 布尔类型
            device=self.device,  # 使用环境设备
        ).reshape(self.num_envs, -1)[:, 0]  # 重塑并取第一列得到一维终止标志
        truncated_1d = torch.as_tensor(  # 把截断标志转为张量
            truncated,  # 原始截断标志
            dtype=torch.bool,  # 布尔类型
            device=self.device,  # 使用环境设备
        ).reshape(self.num_envs, -1)[:, 0]  # 重塑并取第一列得到一维截断标志
        done = terminated_1d | truncated_1d  # 终止或截断都视为回合结束

        self._episode_returns += reward_1d  # 累加当前步奖励到各环境
        self._episode_lengths += 1.0  # 各环境回合长度加 1

        success = info.get(  # 从信息字典取成功标志
            "success",  # 键名为 success
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),  # 缺省为全 False 张量
        )
        success_1d = torch.as_tensor(  # 把成功标志转为张量
            success,  # 原始成功标志
            dtype=torch.bool,  # 布尔类型
            device=self.device,  # 使用环境设备
        ).reshape(self.num_envs)  # 重塑为一维

        if done.any():  # 如果存在任一环境回合结束
            done_idx = done.nonzero(as_tuple=False).squeeze(-1)  # 找出所有结束环境的索引
            for idx_t in done_idx:  # 遍历每个结束环境索引
                idx = int(idx_t.item())  # 转为 Python 整数索引
                ep_return = float(self._episode_returns[idx].detach().cpu().item())  # 取出该环境本回合累计奖励
                ep_length = float(self._episode_lengths[idx].detach().cpu().item())  # 取出该环境本回合长度
                ep_success = float(success_1d[idx].detach().cpu().item())  # 取出该环境本回合成功标志
                self._recent_returns.append(ep_return)  # 将回合奖励加入滑动窗口
                self._recent_lengths.append(ep_length)  # 将回合长度加入滑动窗口
                self._recent_successes.append(ep_success)  # 将成功标志加入滑动窗口
                self._total_episodes += 1  # 累计回合总数加 1
                self._total_successes += int(ep_success)  # 累计成功回合数加 1（成功为 1）
            self._episode_returns[done_idx] = 0.0  # 结束环境的累计奖励清零
            self._episode_lengths[done_idx] = 0.0  # 结束环境的回合长度清零

        self._attach_episode_metrics(info, reward_1d)  # 把回合指标附加到信息字典
        if self._print_stats and self._step_count % self._log_interval == 0:  # 若允许打印且到达打印间隔
            self._print_line(reward_1d)  # 打印一行训练统计
        return obs, reward, terminated, truncated, info  # 返回环境步的原始输出

    def render(self, *args, **kwargs) -> Any:  # 定义渲染方法
        return self._env.render(*args, **kwargs)  # 转发到底层环境渲染

    def close(self) -> None:  # 定义关闭方法
        self._env.close()  # 关闭底层环境

    def _attach_episode_metrics(  # 定义附加回合指标方法
        self,
        info: Any,  # 信息对象
        reward_1d: torch.Tensor,  # 当前步一维奖励
    ) -> None:  # 无返回值
        if not isinstance(info, dict):  # 如果信息不是字典
            return  # 直接返回（无法附加）
        episode = info.setdefault("episode", {})  # 取出或新建 "episode" 子字典
        episode["reward_step_mean"] = reward_1d.mean().detach()  # 记录本步平均奖励
        episode["reward_live_mean"] = self._episode_returns.mean().detach()  # 记录当前存活回合的平均累计奖励
        episode["completed"] = torch.tensor(  # 记录累计完成回合数
            self._total_episodes,  # 累计回合总数
            dtype=torch.float32,  # float32 类型
            device=self.device,  # 使用环境设备
        )
        episode["success_rate_total"] = torch.tensor(  # 记录总体成功率
            self._total_successes / max(self._total_episodes, 1),  # 成功回合数除以总回合数（避免除零）
            dtype=torch.float32,  # float32 类型
            device=self.device,  # 使用环境设备
        )
        if self._recent_returns:  # 如果滑动窗口非空
            episode["reward_episode_mean"] = torch.tensor(  # 记录最近回合平均奖励
                sum(self._recent_returns) / len(self._recent_returns),  # 窗口内奖励求和除以窗口长度
                dtype=torch.float32,  # float32 类型
                device=self.device,  # 使用环境设备
            )
            episode["success_rate"] = torch.tensor(  # 记录最近窗口成功率
                sum(self._recent_successes) / len(self._recent_successes),  # 窗口内成功数求和除以窗口长度
                dtype=torch.float32,  # float32 类型
                device=self.device,  # 使用环境设备
            )
            episode["episode_length_mean"] = torch.tensor(  # 记录最近窗口平均回合长度
                sum(self._recent_lengths) / len(self._recent_lengths),  # 窗口内长度求和除以窗口长度
                dtype=torch.float32,  # float32 类型
                device=self.device,  # 使用环境设备
            )

    def _print_line(self, reward_1d: torch.Tensor) -> None:  # 定义打印一行训练统计的方法
        now = time.perf_counter()  # 取当前高精度时间戳
        dt = max(now - self._last_print_time, 1e-9)  # 计算距上次打印的时间间隔，避免为零
        self._last_print_time = now  # 更新上次打印时间
        env_steps_per_s = self.num_envs * self._log_interval / dt  # 估算每秒执行的环境步数
        step_reward = float(reward_1d.mean().detach().cpu().item())  # 计算本步平均奖励
        live_return = float(self._episode_returns.mean().detach().cpu().item())  # 计算当前存活回合平均累计奖励
        if self._recent_returns:  # 如果滑动窗口非空
            ep_reward = sum(self._recent_returns) / len(self._recent_returns)  # 计算最近回合平均奖励
            success_rate = sum(self._recent_successes) / len(self._recent_successes)  # 计算最近窗口成功率
            ep_length = sum(self._recent_lengths) / len(self._recent_lengths)  # 计算最近窗口平均回合长度
            print(  # 打印包含回合统计的一行
                "[train] "  # 训练日志前缀
                f"step={self._step_count} "  # 当前步数
                f"env_steps={self._step_count * self.num_envs} "  # 累计环境步数
                f"reward_step={step_reward:.3f} "  # 本步平均奖励
                f"reward_ep={ep_reward:.3f} "  # 最近回合平均奖励
                f"success_rate={success_rate:.3f} "  # 最近窗口成功率
                f"ep_len={ep_length:.1f} "  # 最近平均回合长度
                f"episodes={self._total_episodes} "  # 累计回合总数
                f"env_steps/s={env_steps_per_s:.1f}",  # 每秒环境步数
                flush=True,  # 强制刷新输出缓冲
            )
            return  # 返回，结束打印
        print(  # 尚无完成回合时打印不含回合统计的一行
            "[train] "  # 训练日志前缀
            f"step={self._step_count} "  # 当前步数
            f"env_steps={self._step_count * self.num_envs} "  # 累计环境步数
            f"reward_step={step_reward:.3f} "  # 本步平均奖励
            f"live_return={live_return:.3f} "  # 当前存活回合平均累计奖励
            "success_rate=n/a "  # 成功率暂不可用
            "episodes=0 "  # 完成回合数为 0
            f"env_steps/s={env_steps_per_s:.1f}",  # 每秒环境步数
            flush=True,  # 强制刷新输出缓冲
        )
