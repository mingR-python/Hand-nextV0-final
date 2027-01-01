"""skrl wrapper for DexSuite reach-style tasks."""  # 模块文档字符串：用于 DexSuite reach 类任务的 skrl 包装器

from collections.abc import Mapping, Sequence  # 导入 Mapping 与 Sequence 抽象基类，用于类型判断与标注
from typing import Any  # 导入 Any 类型，用于宽松的类型标注

import gymnasium as gym  # 导入 gymnasium 库
import numpy as np  # 导入 NumPy 数值计算库
import torch  # 导入 PyTorch 深度学习库
from gymnasium import spaces  # 从 gymnasium 导入 spaces，用于定义空间
from skrl.envs.wrappers.torch.base import Wrapper  # 从 skrl 导入 torch 包装器基类


def _resolve_device(env: Any, device: torch.device | str | None = None) -> torch.device:  # 定义解析计算设备的函数
    """Return the torch device used by wrapper tensors."""  # 函数文档字符串：返回包装器张量使用的 torch 设备
    if device is not None:  # 如果显式指定了设备
        return torch.device(device)  # 转为 torch.device 并返回
    env_device = getattr(env, "device", None)  # 尝试从环境取 device 属性
    if env_device is not None:  # 如果环境有 device 属性
        return torch.device(env_device)  # 转为 torch.device 并返回
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # 否则按 CUDA 可用性选择默认设备


class DexsuiteReachWrapper(Wrapper):  # 定义 DexSuite reach 任务的 skrl 包装器类
    """DexSuite reach wrapper for skrl (torch).

    The wrapper flattens the nested DexSuite observation dict into a single
    1D vector per environment and adapts reset-by-index behavior to skrl.

    Observation vector layout (per environment):
        [tcp_pos, target_pos, manipulator.qpos, manipulator.qvel, other.action]

    Notes:
        - Actions are moved to self.device and cast to float32.
        - Input actions may be shaped (B, D) or (B, 1, D); the wrapper squeezes
          the middle dimension when present.
        - Rewards and done flags are returned as shape (B, 1).
    """
    # 中文说明：用于 skrl(torch) 的 DexSuite reach 包装器。
    # 把嵌套的 DexSuite 观测字典按环境展平成单个一维向量，并适配按索引重置行为到 skrl。
    # 观测向量布局（每个环境）：[tcp_pos, target_pos, manipulator.qpos, manipulator.qvel, other.action]。
    # 注意事项：动作会移到 self.device 并转为 float32；输入动作可为 (B,D) 或 (B,1,D)，中间维度会被压缩；奖励与结束标志形状为 (B,1)。

    def __init__(self, env: Any, device: torch.device | str | None = None) -> None:  # 定义初始化方法
        """Initialize the skrl wrapper around a DexSuite environment."""  # 方法文档字符串：围绕 DexSuite 环境初始化 skrl 包装器
        super().__init__(env)  # 调用父类初始化
        self._device = _resolve_device(env, device)  # 解析并保存设备

        # ---- Inspect nested observation spaces for dims ----  # 注释：检查嵌套观测空间以获取各维度
        obs_sp = self._env.observation_space  # 取底层环境的观测空间
        state_sp = obs_sp["state"]  # 取观测空间中的 state 子空间

        tcp_sp = state_sp["gripper"]["tcp_pos"]  # 取 TCP 位置子空间
        tgt_sp = state_sp["other"]["target_pos"]  # 取目标位置子空间
        qpos_sp = state_sp["manipulator"]["qpos"]  # 取机械臂关节位置子空间
        qvel_sp = state_sp["manipulator"]["qvel"]  # 取机械臂关节速度子空间

        # Try to locate 'other.action' under 'state' first, then top-level  # 注释：先尝试在 state 下定位 other.action，其次在顶层查找
        act_obs_sp = None  # 初始化动作观测空间为 None
        try:  # 尝试第一种路径
            act_obs_sp = state_sp["other"]["action"]  # 从 state.other.action 取动作观测空间
        except KeyError:  # 若该路径不存在
            try:  # 尝试第二种路径
                act_obs_sp = obs_sp["other"]["action"]  # 从顶层 other.action 取动作观测空间
            except KeyError as e:  # 若仍不存在
                raise KeyError(  # 抛出 KeyError
                    'Could not find observation space for ["other"]["action"] '  # 错误信息：找不到 other.action 的观测空间
                    "(tried under ['state']['other'] and top-level ['other']).",  # 说明已尝试两种路径
                ) from e  # 保留原始异常链

        self._tcp_dim = int(tcp_sp.shape[-1])  # 记录 TCP 位置维度
        self._tgt_dim = int(tgt_sp.shape[-1])  # 记录目标位置维度
        self._qpos_dim = int(qpos_sp.shape[-1])  # 记录关节位置维度
        self._qvel_dim = int(qvel_sp.shape[-1])  # 记录关节速度维度
        self._actobs_dim = int(  # 记录动作观测维度
            act_obs_sp.shape[-1],  # 取动作观测空间最后一维
        )  # dimension of obs["..."]["action"]  # 即 obs["..."]["action"] 的维度

        self._obs_dim = (  # 计算总观测维度
            self._tcp_dim  # TCP 位置维度
            + self._tgt_dim  # 加目标位置维度
            + self._qpos_dim  # 加关节位置维度
            + self._qvel_dim  # 加关节速度维度
            + self._actobs_dim  # 加动作观测维度
        )

        # ---- Action space: ensure per-env Box(D,) ----  # 注释：动作空间：确保为每个环境的 Box(D,)
        act_sp = self._env.action_space  # 取底层环境动作空间
        if isinstance(act_sp, spaces.Box) and len(act_sp.shape) > 1:  # 如果是多维 Box 动作空间
            act_dim = int(act_sp.shape[-1])  # 取最后一维作为动作维度
            try:  # 尝试提取上下界
                low = np.asarray(act_sp.low)  # 动作空间下界转为数组
                high = np.asarray(act_sp.high)  # 动作空间上界转为数组
                if low.shape == act_sp.shape and high.shape == act_sp.shape:  # 如果上下界形状与动作空间一致
                    act_low = low.reshape(-1, act_dim)[0].astype(np.float32)  # 取第一行作为每个动作的下界
                    act_high = high.reshape(-1, act_dim)[0].astype(np.float32)  # 取第一行作为每个动作的上界
                else:  # 形状不一致时
                    act_low = -np.ones(act_dim, dtype=np.float32)  # 用 -1 填充下界
                    act_high = np.ones(act_dim, dtype=np.float32)  # 用 1 填充上界
            except (AttributeError, TypeError, ValueError):  # 提取失败时
                act_low = -np.ones(act_dim, dtype=np.float32)  # 用 -1 填充下界
                act_high = np.ones(act_dim, dtype=np.float32)  # 用 1 填充上界
            self._act_space = spaces.Box(  # 定义动作空间 Box
                low=act_low,  # 下界
                high=act_high,  # 上界
                shape=(act_dim,),  # 形状
                dtype=np.float32,  # float32 类型
            )
        else:  # 否则
            self._act_space = act_sp  # 直接使用原动作空间（已是每环境形状）

        self._obs_space = spaces.Box(  # 定义展平后的观测空间 Box
            low=-np.inf,  # 下界为负无穷
            high=np.inf,  # 上界为正无穷
            shape=(self._obs_dim,),  # 形状为总观测维度
            dtype=np.float32,  # float32 类型
        )

    @property  # 定义只读属性
    def observation_space(self) -> gym.Space:  # 观测空间属性
        """Return the flattened per-environment observation space."""  # 方法文档字符串：返回展平后的每环境观测空间
        return self._obs_space  # 返回展平观测空间

    @property  # 定义只读属性
    def action_space(self) -> gym.Space:  # 动作空间属性
        """Return the per-environment action space expected by skrl."""  # 方法文档字符串：返回 skrl 期望的每环境动作空间
        return self._act_space  # 返回动作空间

    @property  # 定义只读属性
    def num_envs(self) -> int:  # 并行环境数属性
        """Return the number of parallel environments."""  # 方法文档字符串：返回并行环境数
        return int(getattr(self._env, "n_envs", 1))  # 取底层环境 n_envs，默认 1

    @property  # 定义只读属性
    def num_agents(self) -> int:  # 智能体数量属性
        """Return the number of agents, fixed to one for DexSuite tasks."""  # 方法文档字符串：返回智能体数量，DexSuite 任务固定为 1
        return 1  # 返回 1

    @property  # 定义只读属性
    def device(self) -> torch.device:  # 设备属性
        """Return the torch device used by the wrapper tensors."""  # 方法文档字符串：返回包装器张量使用的 torch 设备
        return self._device  # 返回设备

    @staticmethod  # 声明为静态方法
    def _squeeze_batch_1d(x: torch.Tensor) -> torch.Tensor:  # 定义压缩单例中间批维的方法
        """Squeeze a singleton middle batch dimension when present."""  # 方法文档字符串：存在单例中间批维时将其压缩
        if x.ndim == 3 and x.shape[1] == 1:  # 如果是三维且中间维为 1
            return x.squeeze(1)  # 压缩中间维
        return x  # 否则原样返回

    @staticmethod  # 声明为静态方法
    def _ensure_2d(x: torch.Tensor) -> torch.Tensor:  # 定义升维到二维的方法
        """Promote a 1D observation tensor to shape `(1, D)`."""  # 方法文档字符串：把一维观测张量升维为 (1, D)
        if x.ndim == 1:  # 如果是一维
            return x.unsqueeze(0)  # 在第 0 维增加一维
        return x  # 否则原样返回

    @staticmethod  # 声明为静态方法
    def _to_batch_column(  # 定义转为批列张量的方法
        x: Any,  # 标量、向量或矩阵数据
        batch_size: int,  # 批大小
        *,
        dtype,  # 目标数据类型
        device,  # 目标设备
    ) -> torch.Tensor:  # 返回 (B, 1) 张量
        """Convert scalar or vector data to a minimal `(B, 1)` tensor."""  # 方法文档字符串：把标量或向量数据转为最小的 (B, 1) 张量
        t = torch.as_tensor(x, dtype=dtype, device=device)  # 转为目标类型与设备上的张量
        if t.ndim == 2:  # 如果是二维
            return t if t.shape[1] == 1 else t[:, :1]  # 列数为 1 直接返回，否则取第一列
        if t.ndim == 1:  # 如果是一维
            return t.reshape(batch_size, 1)  # 重塑为 (B, 1)
        if t.ndim == 0:  # 如果是标量
            return t.view(1, 1).expand(batch_size, 1)  # 扩成 (1,1) 再广播为 (B, 1)
        return t.reshape(batch_size, -1)[:, :1]  # 其他情况重塑并取第一列

    @staticmethod  # 声明为静态方法
    def _path_exists(obs: Any, path: Sequence[str]) -> bool:  # 定义判断嵌套路径是否存在的方法
        """Return whether a nested mapping path exists."""  # 方法文档字符串：返回嵌套映射路径是否存在
        node = obs  # 从根节点开始
        for key in path:  # 逐级遍历路径
            if not isinstance(node, Mapping) or key not in node:  # 若当前节点不是映射或缺少键
                return False  # 返回不存在
            node = node[key]  # 进入下一层
        return True  # 全部键都存在则返回存在

    def _grab_as_tensor(  # 定义按路径读取张量的方法
        self,
        obs: Any,  # 观测对象
        path: Sequence[str],  # 嵌套键路径
        *,
        dtype=torch.float32,  # 目标数据类型，默认 float32
    ) -> torch.Tensor:  # 返回二维张量
        """Read a nested observation path and return it as a 2D torch tensor."""  # 方法文档字符串：读取嵌套观测路径并返回二维 torch 张量
        node = obs  # 从根节点开始
        for k in path:  # 逐级遍历路径
            node = node[k]  # 进入下一层
        t = node if torch.is_tensor(node) else torch.as_tensor(node)  # 若已是张量直接用，否则转换
        return self._ensure_2d(self._squeeze_batch_1d(t)).to(  # 压缩中间维、升维到二维并转移到设备与类型
            self.device,  # 目标设备
            dtype=dtype,  # 目标数据类型
        )

    def _grab_first_as_tensor(  # 定义尝试多个路径读取张量的方法
        self,
        obs: Any,  # 观测对象
        path_options: Sequence[Sequence[str]],  # 候选路径列表
        *,
        dtype=torch.float32,  # 目标数据类型，默认 float32
    ) -> torch.Tensor:  # 返回二维张量
        """Try multiple observation paths and return the first valid tensor."""  # 方法文档字符串：尝试多个观测路径并返回第一个有效的张量
        for path in path_options:  # 遍历候选路径
            if self._path_exists(obs, path):  # 如果该路径存在
                return self._grab_as_tensor(obs, path, dtype=dtype)  # 读取并返回
        raise KeyError(  # 所有路径都不存在则抛出异常
            f"None of the candidate paths exist: {path_options}",  # 错误信息包含候选路径
        )

    def _extract_parts(  # 定义提取观测分量的方法
        self,
        obs: Any,  # 观测对象
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回五个分量张量
        """Extract and batch-align the observation components used by skrl."""  # 方法文档字符串：提取并对齐 skrl 使用的观测分量
        tcp = self._grab_as_tensor(obs, ["state", "gripper", "tcp_pos"])  # 读取 TCP 位置
        tgt = self._grab_as_tensor(obs, ["state", "other", "target_pos"])  # 读取目标位置
        qpos = self._grab_as_tensor(obs, ["state", "manipulator", "qpos"])  # 读取关节位置
        qvel = self._grab_as_tensor(obs, ["state", "manipulator", "qvel"])  # 读取关节速度
        act_obs = self._grab_first_as_tensor(  # 读取动作观测（尝试两种路径）
            obs,  # 观测对象
            (["state", "other", "action"], ["other", "action"]),  # 候选路径
        )

        # Align batch sizes (expand 1 to B as needed).  # 注释：对齐批大小（必要时把 1 扩展为 B）
        batch_size = max(  # 取各分量的最大批大小
            tcp.shape[0],  # TCP 的批大小
            tgt.shape[0],  # 目标的批大小
            qpos.shape[0],  # 关节位置的批大小
            qvel.shape[0],  # 关节速度的批大小
            act_obs.shape[0],  # 动作观测的批大小
        )

        def _align(x: torch.Tensor) -> torch.Tensor:  # 定义内部对齐函数
            return (  # 返回对齐后的张量
                x  # 若批大小已一致则直接用
                if x.shape[0] == batch_size  # 判断条件
                else (x.expand(batch_size, x.shape[1]) if x.shape[0] == 1 else x)  # 批为 1 则广播，否则原样
            )

        return _align(tcp), _align(tgt), _align(qpos), _align(qvel), _align(act_obs)  # 返回对齐后的五个分量

    def _flatten_obs(self, obs: Any) -> torch.Tensor:  # 定义展平观测的方法
        """Flatten a DexSuite reach observation into a `(B, D)` tensor."""  # 方法文档字符串：把 DexSuite reach 观测展平为 (B, D) 张量
        tcp, tgt, qpos, qvel, act_obs = self._extract_parts(obs)  # 提取五个分量
        return torch.cat([tcp, tgt, qpos, qvel, act_obs], dim=-1)  # 沿最后一维拼接并返回

    def _env_uses_autoreset(self, info: Any) -> bool:  # 定义判断环境是否自动重置的方法
        """Return whether DexSuite already reset done rows inside step."""  # 方法文档字符串：返回 DexSuite 是否已在 step 内部重置结束行
        return isinstance(info, dict) and "needs_reset" in info  # info 为字典且包含 needs_reset 即视为自动重置

    def step(  # 定义执行一步的方法
        self,
        actions: torch.Tensor,  # 输入动作张量
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]:  # 返回观测、奖励、终止、截断与信息
        """Step the wrapped environment and return skrl-shaped tensors."""  # 方法文档字符串：步进被包装的环境并返回 skrl 形状的张量
        if not torch.is_tensor(actions):  # 如果动作不是张量
            actions = torch.as_tensor(actions)  # 转为张量
        actions = self._squeeze_batch_1d(actions)  # 压缩中间单例批维
        actions = actions.to(self.device, dtype=torch.float32)  # 转移到设备并转为 float32

        obs, reward, terminated, truncated, info = self._env.step(actions * 0.5)  # 将动作乘以 0.5 后送入底层环境

        observation = self._flatten_obs(obs)  # 展平观测
        batch_size = observation.shape[0]  # 取批大小

        reward2d = self._to_batch_column(  # 把奖励转为 (B, 1)
            reward,  # 奖励
            batch_size,  # 批大小
            dtype=torch.float32,  # float32 类型
            device=self._device,  # 设备
        )
        terminated2d = self._to_batch_column(  # 把终止标志转为 (B, 1)
            terminated,  # 终止标志
            batch_size,  # 批大小
            dtype=torch.bool,  # 布尔类型
            device=self._device,  # 设备
        )
        truncated2d = self._to_batch_column(  # 把截断标志转为 (B, 1)
            truncated,  # 截断标志
            batch_size,  # 批大小
            dtype=torch.bool,  # 布尔类型
            device=self._device,  # 设备
        )

        # Some gym-like envs require the wrapper to reset done rows. BaseEnv  # 注释：一些类 gym 环境要求包装器重置结束行。BaseEnv
        # already auto-resets and marks this through info["needs_reset"], so do  # 已自动重置并通过 info["needs_reset"] 标记，因此不要
        # not reset those rows a second time.  # 再次重置这些行
        done_mask = terminated2d[:, 0] | truncated2d[:, 0]  # (B,)  # 计算结束掩码（终止或截断）
        if (  # 如果同时满足以下条件
            done_mask.any().item()  # 存在结束的行
            and hasattr(self._env, "reset_env_idx")  # 且底层环境有按索引重置方法
            and not self._env_uses_autoreset(info)  # 且底层环境未自动重置
        ):
            reset_idx = done_mask.nonzero(as_tuple=False).squeeze(-1)  # 找出需要重置的行索引（cuda 索引）
            reset_idx_cpu = reset_idx.detach().long().cpu()  # 转为 CPU 上的长整型索引

            reset_obs, _ = self._env.reset_env_idx(reset_idx_cpu)  # 按索引重置这些环境

            # Extract new parts after reset  # 注释：提取重置后的新分量
            new_rows = self._flatten_obs(reset_obs)  # 展平重置后的观测

            # Patch: handle whether reset_obs returned B rows or only len(reset_idx)  # 注释：处理 reset_obs 返回全部 B 行还是仅重置行数
            if new_rows.shape[0] == observation.shape[0]:  # 若返回全部行
                observation[reset_idx] = new_rows[reset_idx]  # 只替换重置行
            elif new_rows.shape[0] == reset_idx.numel():  # 若仅返回重置行数
                observation[reset_idx] = new_rows  # 直接替换
            else:  # 其他情况
                observation[reset_idx] = new_rows[: reset_idx.numel()]  # 取前若干行替换

        return observation, reward2d, terminated2d, truncated2d, info  # 返回观测、奖励、终止、截断与信息

    def reset(self) -> tuple[torch.Tensor, Any]:  # 定义重置方法
        """Reset the wrapped environment and return a flattened observation."""  # 方法文档字符串：重置被包装环境并返回展平观测
        obs, info = self._env.reset()  # 调用底层环境重置

        return self._flatten_obs(obs), info  # 返回展平观测与信息

    def reset_by_idx(  # 定义按索引重置方法
        self,
        env_idx: torch.Tensor | Sequence[int] | None = None,  # 要重置的环境索引，默认 None（全部）
    ) -> tuple[torch.Tensor, Any]:  # 返回展平观测与信息
        """Reset selected vectorized env rows and return flattened observations."""  # 方法文档字符串：重置选定的向量化环境行并返回展平观测
        if not hasattr(self._env, "reset_env_idx"):  # 若底层环境不支持按索引重置
            return self.reset()  # 退化为全部重置
        reset_idx = None  # 初始化索引为 None
        if env_idx is not None:  # 如果指定了索引
            reset_idx = torch.as_tensor(env_idx, dtype=torch.long).detach().cpu()  # 转为 CPU 上的长整型索引
        obs, info = self._env.reset_env_idx(reset_idx)  # 调用底层按索引重置
        return self._flatten_obs(obs), info  # 返回展平观测与信息

    def render(self, *args, **kwargs) -> Any:  # 定义渲染方法
        """Forward rendering to the wrapped environment."""  # 方法文档字符串：把渲染转发给被包装环境
        return self._env.render(*args, **kwargs)  # 调用底层环境渲染

    def close(self) -> None:  # 定义关闭方法
        """Close the wrapped environment."""  # 方法文档字符串：关闭被包装环境
        self._env.close()  # 关闭底层环境


class DexsuiteLiftWrapper(Wrapper):  # 定义 DexSuite lift 任务的 skrl 包装器类
    """Parallel-friendly DexSuite lift wrapper for skrl."""  # 类文档字符串：面向 skrl 的并行友好 DexSuite lift 包装器

    _ARM_ACTION_SCALE_RAD = 2.0  # 臂动作的缩放系数（弧度），把归一化动作映射到关节目标偏移
    _ARM_MAX_DELTA_RAD = 0.15  # 臂每步最大关节目标变化量（弧度），用于限速

    def __init__(self, env: Any, device: torch.device | str | None = None) -> None:  # 定义初始化方法
        """Initialize the skrl wrapper around a DexSuite lift environment."""  # 方法文档字符串：围绕 DexSuite lift 环境初始化 skrl 包装器
        super().__init__(env)  # 调用父类初始化
        self._device = _resolve_device(env, device)  # 解析并保存设备
        self._arm_dim = int(getattr(self._env.robot.arm_ctrl, "dof", 7))  # 取臂控制器的自由度（默认 7）
        self._last_arm_q_target: torch.Tensor | None = None  # 上一次臂关节目标（用于限速），初始 None
        self._arm_home_q, self._arm_lo, self._arm_hi = self._arm_joint_limits()  # 读取臂的起始位姿与关节上下限

        state_space = self._env.observation_space["state"]  # 取观测空间的 state 子空间
        tcp_space = state_space["gripper"]["tcp_pos"]  # 取 TCP 位置子空间
        cube_space = state_space["other"]["cube_pos"]  # 取立方体位置子空间
        target_space = state_space["other"]["target_pos"]  # 取目标位置子空间
        qpos_space = state_space["manipulator"]["qpos"]  # 取关节位置子空间
        qvel_space = state_space["manipulator"]["qvel"]  # 取关节速度子空间
        gripper_space = state_space["gripper"]  # 取夹爪子空间
        try:  # 尝试取动作观测空间
            action_obs_space = state_space["other"]["action"]  # 从 state.other.action 取
        except KeyError:  # 若不存在
            action_obs_space = self._env.observation_space["other"]["action"]  # 从顶层 other.action 取
        self._tactile_pad_names = ()  # 初始化触觉垫名称为空元组
        try:  # 尝试取触觉空间
            tactile_space = gripper_space["tactile"]  # 从夹爪空间取 tactile
        except (KeyError, TypeError):  # 若不存在或类型错误
            tactile_space = None  # 置为 None
        self._tactile_pad_names = self._tactile_pad_names_from_space(tactile_space)  # 从触觉空间解析触觉垫名称
        tactile_dim = 2 * len(self._tactile_pad_names)  # 触觉特征维度 = 2 倍触觉垫数量（接触 + 力）

        self._obs_dim = int(  # 计算总观测维度
            tcp_space.shape[-1]  # TCP 位置维度
            + cube_space.shape[-1]  # 加立方体位置维度
            + target_space.shape[-1]  # 加目标位置维度
            + tcp_space.shape[-1]  # 再加 TCP 位置维度（用于到抓取点的向量）
            + cube_space.shape[-1]  # 再加立方体位置维度（用于到目标的向量）
            + qpos_space.shape[-1]  # 加关节位置维度
            + qvel_space.shape[-1]  # 加关节速度维度
            + action_obs_space.shape[-1]  # 加动作观测维度
            + tactile_dim,  # 加触觉特征维度
        )

        action_space = self._env.action_space  # 取底层环境动作空间
        action_dim = int(action_space.shape[-1])  # 取动作维度
        self._act_space = spaces.Box(  # 定义动作空间 Box
            low=np.ones(action_dim, dtype=np.float32) * action_space.low.min(),  # 下界用全 1 乘最小下界
            high=np.ones(action_dim, dtype=np.float32) * action_space.high.max(),  # 上界用全 1 乘最大上界
            shape=(action_dim,),  # 形状
            dtype=np.float32,  # float32 类型
        )
        self._obs_space = spaces.Box(  # 定义展平观测空间 Box
            low=-np.inf,  # 下界负无穷
            high=np.inf,  # 上界正无穷
            shape=(self._obs_dim,),  # 形状为总观测维度
            dtype=np.float32,  # float32 类型
        )

    @staticmethod  # 声明为静态方法
    def _tactile_pad_names_from_space(tactile_space: Any) -> tuple[str, ...]:  # 定义解析触觉垫名称的方法
        if isinstance(tactile_space, spaces.Dict):  # 如果是 Dict 空间
            tactile_space = tactile_space.spaces  # 取内部 spaces 字典
        pad_names = [  # 构建存在的触觉垫名称列表
            name  # 候选名称
            for name in ("left_elastomer", "right_elastomer")  # 遍历左右弹性体触觉垫
            if DexsuiteLiftWrapper._has_tactile_pad(tactile_space, name)  # 仅保留存在的触觉垫
        ]
        return tuple(pad_names) if len(pad_names) == 2 else ()  # 两个都在才返回元组，否则返回空元组

    @staticmethod  # 声明为静态方法
    def _has_tactile_pad(tactile_space: Any, name: str) -> bool:  # 定义判断是否存在指定触觉垫的方法
        try:  # 尝试用 in 判断
            return name in tactile_space  # 返回成员判断结果
        except TypeError:  # 若对象不支持 in
            pass  # 忽略，继续尝试
        try:  # 尝试用下标访问
            tactile_space[name]  # 访问该键
        except (KeyError, TypeError):  # 若键不存在或类型错误
            return False  # 返回不存在
        return True  # 访问成功则返回存在

    @property  # 定义只读属性
    def observation_space(self) -> spaces.Box:  # 观测空间属性
        """Return the flattened per-environment observation space."""  # 方法文档字符串：返回展平后的每环境观测空间
        return self._obs_space  # 返回展平观测空间

    @property  # 定义只读属性
    def action_space(self) -> spaces.Box:  # 动作空间属性
        """Return the per-environment action space."""  # 方法文档字符串：返回每环境动作空间
        return self._act_space  # 返回动作空间

    @property  # 定义只读属性
    def num_envs(self) -> int:  # 并行环境数属性
        """Return the number of parallel environments."""  # 方法文档字符串：返回并行环境数
        return int(getattr(self._env, "n_envs", 1))  # 取底层环境 n_envs，默认 1

    @property  # 定义只读属性
    def num_agents(self) -> int:  # 智能体数量属性
        """Return the number of agents, fixed to one."""  # 方法文档字符串：返回智能体数量，固定为 1
        return 1  # 返回 1

    @property  # 定义只读属性
    def device(self) -> torch.device:  # 设备属性
        """Return the torch device used by the wrapper."""  # 方法文档字符串：返回包装器使用的 torch 设备
        return self._device  # 返回设备

    def _grab(self, obs: Any, path: Sequence[str]) -> torch.Tensor:  # 定义按路径读取二维张量的方法
        """Read a nested observation path and return a 2D float32 tensor."""  # 方法文档字符串：读取嵌套观测路径并返回二维 float32 张量
        value = obs  # 从根节点开始
        for part in path:  # 逐级遍历路径
            value = value[part]  # 进入下一层
        tensor = torch.as_tensor(value, device=self._device, dtype=torch.float32)  # 转为设备上的 float32 张量
        if tensor.ndim == 1:  # 如果是一维
            tensor = tensor.unsqueeze(0)  # 升维到二维
        return tensor  # 返回张量

    def _arm_joint_limits(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 定义读取臂关节上下限的方法
        """Return arm home and joint limits used by Isaac-like action scaling."""  # 方法文档字符串：返回用于类 Isaac 动作缩放的臂起始位姿与关节上下限
        ctrl = self._env.robot.arm_ctrl  # 取臂控制器
        home_q = getattr(ctrl, "home_q", None)  # 取起始关节位姿
        lo = getattr(ctrl, "_lo_1d", None)  # 取关节下界
        hi = getattr(ctrl, "_hi_1d", None)  # 取关节上界
        if home_q is None or lo is None or hi is None:  # 如果任一缺失
            raise RuntimeError(  # 抛出运行时异常
                "DexsuiteLiftWrapper requires a built normalized joint_position "  # 错误信息：需要带起始位姿与关节上下限的归一化关节位置臂控制器
                "arm controller with home_q and joint limits.",  # 错误信息后半段
            )
        home_q = torch.as_tensor(home_q, device=self._device, dtype=torch.float32)  # 转为设备上的 float32 张量
        lo = torch.as_tensor(lo, device=self._device, dtype=torch.float32)  # 转为设备上的 float32 张量
        hi = torch.as_tensor(hi, device=self._device, dtype=torch.float32)  # 转为设备上的 float32 张量
        return home_q[: self._arm_dim], lo[: self._arm_dim], hi[: self._arm_dim]  # 返回截取臂自由度长度的起始位姿与上下限

    def _normalise_arm_q(self, q_target: torch.Tensor) -> torch.Tensor:  # 定义臂关节目标归一化的方法
        """Map arm joint targets in radians to normalized controller targets."""  # 方法文档字符串：把弧度制的臂关节目标映射为归一化控制器目标
        denom = (self._arm_hi - self._arm_lo).clamp(min=1e-6)  # 计算关节范围（下界截断避免除零）
        return 2.0 * (q_target - self._arm_lo) / denom - 1.0  # 归一化到 [-1, 1] 并返回

    def _current_arm_q_from_obs(self, obs: Any) -> torch.Tensor:  # 定义从观测读取当前臂关节位置的方法
        """Read current arm qpos from an observation dict."""  # 方法文档字符串：从观测字典读取当前臂关节位置
        return self._grab(obs, ["state", "manipulator", "qpos"])[:, : self._arm_dim]  # 读取关节位置并截取臂自由度长度

    def _set_last_arm_target_from_obs(  # 定义根据观测初始化或修正限速参考的方法
        self,
        obs: Any,  # 观测对象
        env_idx: torch.Tensor | Sequence[int] | None = None,  # 要修正的环境索引，默认 None（全部）
    ) -> None:  # 无返回值
        """Initialize or patch the slew-limit reference from observed qpos."""  # 方法文档字符串：根据观测到的 qpos 初始化或修正限速参考
        arm_q = self._current_arm_q_from_obs(obs).detach().clone()  # 读取当前臂关节位置并脱离计算图复制
        if env_idx is None or self._last_arm_q_target is None:  # 如果索引为空或参考尚未初始化
            self._last_arm_q_target = arm_q  # 直接设为当前关节位置
            return  # 返回
        idx = torch.as_tensor(env_idx, dtype=torch.long, device=self._device)  # 把索引转为设备上的长整型张量
        if arm_q.shape[0] == self.num_envs:  # 如果返回全部环境行
            self._last_arm_q_target[idx] = arm_q[idx]  # 只更新指定行
        else:  # 否则仅返回重置行
            self._last_arm_q_target[idx] = arm_q[: idx.numel()]  # 取前若干行更新

    def _map_actions(self, actions: torch.Tensor) -> torch.Tensor:  # 定义映射策略动作到关节目标的方法
        """Map policy actions to conservative normalized joint-position targets."""  # 方法文档字符串：把策略动作映射为保守的归一化关节位置目标
        mapped = actions.clone()  # 复制动作张量
        arm_policy = mapped[:, : self._arm_dim].clamp(-1.0, 1.0)  # 取臂动作部分并裁剪到 [-1, 1]
        q_target = self._arm_home_q + self._ARM_ACTION_SCALE_RAD * arm_policy  # 由起始位姿加缩放后的动作得到关节目标（弧度）
        q_target = torch.minimum(torch.maximum(q_target, self._arm_lo), self._arm_hi)  # 把关节目标裁剪到上下限内

        if self._last_arm_q_target is None:  # 如果限速参考尚未初始化
            self._last_arm_q_target = self._arm_home_q.view(1, -1).expand(  # 用起始位姿广播成 (B, D)
                actions.shape[0],  # 批大小
                -1,  # 保留第二维
            ).clone()  # 复制
        if self._last_arm_q_target.shape[0] != actions.shape[0]:  # 如果参考行数与当前批不一致
            self._last_arm_q_target = self._last_arm_q_target[:1].expand(  # 取第一行广播到当前批大小
                actions.shape[0],  # 批大小
                -1,  # 保留第二维
            ).clone()  # 复制

        delta = (q_target - self._last_arm_q_target).clamp(  # 计算目标变化量并裁剪到限速范围
            -self._ARM_MAX_DELTA_RAD,  # 负向最大变化量
            self._ARM_MAX_DELTA_RAD,  # 正向最大变化量
        )
        q_target = self._last_arm_q_target + delta  # 加上裁剪后的变化量得到最终目标
        self._last_arm_q_target = q_target.detach().clone()  # 更新限速参考并脱离计算图复制
        mapped[:, : self._arm_dim] = self._normalise_arm_q(q_target).clamp(-1.0, 1.0)  # 把最终目标归一化并写回臂动作部分
        if mapped.shape[1] >= self._arm_dim + 2:  # 如果动作还包含至少 2 维夹爪动作
            gripper_raw = actions[:, self._arm_dim : self._arm_dim + 2].clamp(  # 取原始夹爪两维并裁剪
                -1.0,  # 下界
                1.0,  # 上界
            )
            close_cmd = (gripper_raw[:, 1] - gripper_raw[:, 0]).mul(0.5).clamp(  # 由两维差值计算闭合命令并裁剪
                -1.0,  # 下界
                1.0,  # 上界
            )
            mapped[:, self._arm_dim] = -close_cmd  # 第一维写入负闭合命令
            mapped[:, self._arm_dim + 1] = close_cmd  # 第二维写入正闭合命令
        return mapped  # 返回映射后的动作

    def _extract_parts(  # 定义提取观测分量的方法
        self,
        obs: Any,  # 观测对象
    ) -> tuple[  # 返回九个分量
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Extract the observation components used by the wrapper."""  # 方法文档字符串：提取包装器使用的观测分量
        tcp = self._grab(obs, ["state", "gripper", "tcp_pos"])  # 读取 TCP 位置
        cube = self._grab(obs, ["state", "other", "cube_pos"])  # 读取立方体位置
        target = self._grab(obs, ["state", "other", "target_pos"])  # 读取目标位置
        qpos = self._grab(obs, ["state", "manipulator", "qpos"])  # 读取关节位置
        qvel = self._grab(obs, ["state", "manipulator", "qvel"])  # 读取关节速度
        action_obs = self._grab(obs, ["state", "other", "action"])  # 读取动作观测
        tactile = self._tactile_summary(obs, tcp.shape[0])  # 计算触觉摘要特征
        tcp_to_grasp = cube + torch.tensor(  # 计算 TCP 到抓取点的向量：立方体位置加抓取偏移
            [0.0, 0.0, 0.018],  # 抓取点相对立方体中心的偏移（z 方向 0.018 米）
            dtype=torch.float32,  # float32 类型
            device=self._device,  # 使用设备
        ) - tcp  # 减去 TCP 位置得到向量
        cube_to_target = target - cube  # 计算立方体到目标的向量
        return tcp, cube, target, tcp_to_grasp, cube_to_target, qpos, qvel, action_obs, tactile  # 返回九个分量

    def _tactile_summary(self, obs: Any, batch_size: int) -> torch.Tensor:  # 定义计算触觉摘要的方法
        """Return compact tactile features `[contacts..., force_norms...]`."""  # 方法文档字符串：返回紧凑触觉特征 [接触..., 力范数...]
        if not self._tactile_pad_names:  # 如果没有触觉垫
            return torch.empty((batch_size, 0), dtype=torch.float32, device=self._device)  # 返回 (B, 0) 空张量
        tactile = obs["state"]["gripper"].get("tactile", {})  # 取触觉字典（缺省为空字典）
        features = []  # 初始化特征列表
        for pad_name in self._tactile_pad_names:  # 遍历每个触觉垫，先收集接触特征
            pad = tactile.get(pad_name, {})  # 取该触觉垫字典
            contact = torch.as_tensor(  # 把接触标志转为张量
                pad.get("contact", torch.zeros(batch_size, 1)),  # 缺省为 (B,1) 零张量
                device=self._device,  # 设备
                dtype=torch.float32,  # float32 类型
            ).reshape(batch_size, -1)[:, :1]  # 重塑并取第一列
            features.append(contact)  # 加入特征列表
        for pad_name in self._tactile_pad_names:  # 遍历每个触觉垫，再收集力范数特征
            pad = tactile.get(pad_name, {})  # 取该触觉垫字典
            force_norm = torch.as_tensor(  # 把力范数转为张量
                pad.get("force_norm", torch.zeros(batch_size, 1)),  # 缺省为 (B,1) 零张量
                device=self._device,  # 设备
                dtype=torch.float32,  # float32 类型
            ).reshape(batch_size, -1)[:, :1]  # 重塑并取第一列
            features.append(force_norm)  # 加入特征列表
        return torch.cat(features, dim=-1)  # 沿最后一维拼接所有特征并返回

    def _flatten_obs(self, obs: Any) -> torch.Tensor:  # 定义展平观测的方法
        """Flatten a DexSuite lift observation into a `(B, D)` tensor."""  # 方法文档字符串：把 DexSuite lift 观测展平为 (B, D) 张量
        tcp, cube, target, tcp_to_grasp, cube_to_target, qpos, qvel, action_obs, tactile = (  # 解包九个观测分量
            self._extract_parts(obs)  # 提取分量
        )
        return torch.cat(  # 沿最后一维拼接所有分量
            [tcp, cube, target, tcp_to_grasp, cube_to_target, qpos, qvel, action_obs, tactile],  # 分量列表
            dim=-1,  # 拼接维度
        )

    @staticmethod  # 声明为静态方法
    def _env_uses_autoreset(info: Any) -> bool:  # 定义判断环境是否自动重置的方法
        return isinstance(info, dict) and "needs_reset" in info  # info 为字典且包含 needs_reset 即视为自动重置

    def step(  # 定义执行一步的方法
        self,
        actions: torch.Tensor,  # 输入动作张量
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]:  # 返回观测、奖励、终止、截断与信息
        """Step the wrapped environment and return skrl-shaped outputs."""  # 方法文档字符串：步进被包装环境并返回 skrl 形状的输出
        actions = torch.as_tensor(actions, device=self._device, dtype=torch.float32)  # 把动作转为设备上的 float32 张量
        if actions.ndim == 3 and actions.shape[1] == 1:  # 如果是三维且中间维为 1
            actions = actions.squeeze(1)  # 压缩中间维
        obs, reward, terminated, truncated, info = self._env.step(self._map_actions(actions))  # 映射动作后送入底层环境

        observation = self._flatten_obs(obs)  # 展平观测

        batch_size = observation.shape[0]  # 取批大小
        reward = torch.as_tensor(  # 把奖励转为张量
            reward,  # 奖励
            device=self._device,  # 设备
            dtype=torch.float32,  # float32 类型
        ).reshape(batch_size, 1)  # 重塑为 (B, 1)
        terminated = torch.as_tensor(  # 把终止标志转为张量
            terminated,  # 终止标志
            device=self._device,  # 设备
            dtype=torch.bool,  # 布尔类型
        ).reshape(batch_size, 1)  # 重塑为 (B, 1)
        truncated = torch.as_tensor(  # 把截断标志转为张量
            truncated,  # 截断标志
            device=self._device,  # 设备
            dtype=torch.bool,  # 布尔类型
        ).reshape(batch_size, 1)  # 重塑为 (B, 1)

        done_mask = terminated[:, 0] | truncated[:, 0]  # 计算结束掩码
        if self._env_uses_autoreset(info):  # 如果环境已自动重置
            reset_idx = done_mask.nonzero(as_tuple=False).squeeze(-1)  # 找出结束行索引
            if reset_idx.numel() > 0:  # 如果存在结束行
                self._set_last_arm_target_from_obs(obs, reset_idx)  # 用重置后观测修正这些行的限速参考
        if (  # 如果同时满足以下条件
            done_mask.any()  # 存在结束行
            and hasattr(self._env, "reset_env_idx")  # 且环境支持按索引重置
            and not self._env_uses_autoreset(info)  # 且环境未自动重置
        ):
            reset_idx = done_mask.nonzero(as_tuple=False).squeeze(-1).cpu()  # 找出结束行索引并移到 CPU
            reset_obs, _ = self._env.reset_env_idx(reset_idx)  # 按索引重置
            new_rows = self._flatten_obs(reset_obs)  # 展平重置后的观测
            observation[reset_idx] = new_rows[: len(reset_idx)]  # 替换观测中的重置行
            self._set_last_arm_target_from_obs(reset_obs, reset_idx)  # 修正限速参考

        return observation, reward, terminated, truncated, info  # 返回观测、奖励、终止、截断与信息

    def render(self, *args, **kwargs) -> Any:  # 定义渲染方法
        """Forward rendering to the wrapped environment."""  # 方法文档字符串：把渲染转发给被包装环境
        return self._env.render(*args, **kwargs)  # 调用底层环境渲染

    def close(self) -> None:  # 定义关闭方法
        """Close the wrapped environment."""  # 方法文档字符串：关闭被包装环境
        self._env.close()  # 关闭底层环境

    def reset(self) -> tuple[torch.Tensor, Any]:  # 定义重置方法
        """Reset the wrapped environment and return a flattened observation."""  # 方法文档字符串：重置被包装环境并返回展平观测
        obs, info = self._env.reset()  # 调用底层环境重置
        self._set_last_arm_target_from_obs(obs)  # 用重置后观测初始化限速参考
        return self._flatten_obs(obs), info  # 返回展平观测与信息

    def reset_by_idx(  # 定义按索引重置方法
        self,
        env_idx: torch.Tensor | Sequence[int] | None = None,  # 要重置的环境索引，默认 None（全部）
    ) -> tuple[torch.Tensor, Any]:  # 返回展平观测与信息
        """Reset selected vectorized env rows and return flattened observations."""  # 方法文档字符串：重置选定的向量化环境行并返回展平观测
        if not hasattr(self._env, "reset_env_idx"):  # 若环境不支持按索引重置
            return self.reset()  # 退化为全部重置
        reset_idx = None  # 初始化索引为 None
        if env_idx is not None:  # 如果指定了索引
            reset_idx = torch.as_tensor(env_idx, dtype=torch.long).detach().cpu()  # 转为 CPU 上的长整型索引
        obs, info = self._env.reset_env_idx(reset_idx)  # 调用底层按索引重置
        self._set_last_arm_target_from_obs(obs, reset_idx)  # 修正限速参考
        return self._flatten_obs(obs), info  # 返回展平观测与信息


class DexsuiteSortingWrapper(Wrapper):  # 形状×颜色分拣任务的 skrl 包装器
    """Flat low-dimensional observation wrapper for sorting_shape_color (single env)."""  # 类文档字符串

    def __init__(self, env: Any, device: torch.device | str | None = None) -> None:  # 初始化包装器
        super().__init__(env)  # 调用父类初始化
        self._device = _resolve_device(env, device)  # 解析设备
        if hasattr(env, "rl_enabled"):  # 分拣环境支持 RL 开关
            env.rl_enabled = True  # 打开奖励/成功/失败计算
        state = env.observation_space["state"]  # 取状态子空间
        manip, grip, other = state["manipulator"], state["gripper"], state["other"]  # 拆分子空间
        self._obs_dim = int(  # 计算展平后的观测维度
            manip["qpos"].shape[-1] + manip["qvel"].shape[-1]  # 机械臂关节位置与速度
            + manip["eef_pos"].shape[-1] + manip["eef_quat"].shape[-1]  # 末端位姿
            + grip["qpos"].shape[-1] + grip["qvel"].shape[-1]  # 手部关节位置与速度
            + grip["tcp_pos"].shape[-1]  # TCP 位置
            + int(np.prod(other["sorting_object_pos"].shape))  # 物体坐标
            + int(np.prod(other["sorting_target_pos"].shape))  # 颜色槽坐标
        )
        self._obs_space = spaces.Box(-np.inf, np.inf, (self._obs_dim,), np.float32)  # 展平观测空间
        self._act_space = env.action_space  # 动作空间

    @property  # 只读属性
    def observation_space(self) -> gym.Space:  # 观测空间
        return self._obs_space  # 返回展平空间

    @property  # 只读属性
    def action_space(self) -> gym.Space:  # 动作空间
        return self._act_space  # 返回动作空间

    @property  # 只读属性
    def num_envs(self) -> int:  # 并行环境数
        return int(getattr(self._env, "n_envs", 1))  # 默认 1

    @property  # 只读属性
    def num_agents(self) -> int:  # 智能体数
        return 1  # 单智能体

    @property  # 只读属性
    def device(self) -> torch.device:  # 设备
        return self._device  # 返回设备

    def _flat_obs(self, obs: Any) -> torch.Tensor:  # 展平嵌套观测
        state = obs["state"]  # 取状态
        manip, grip, other = state["manipulator"], state["gripper"], state["other"]  # 拆分子字典
        parts = [  # 按固定顺序拼接
            manip["qpos"], manip["qvel"], manip["eef_pos"], manip["eef_quat"],  # 机械臂部分
            grip["qpos"], grip["qvel"], grip["tcp_pos"],  # 手部部分
            other["sorting_object_pos"], other["sorting_target_pos"],  # 物体与颜色槽
        ]
        values = [torch.as_tensor(part, dtype=torch.float32, device=self._device).reshape(-1) for part in parts]  # 逐个展平
        return torch.cat(values).unsqueeze(0)  # 拼接为 (1, dim)

    def reset(self) -> tuple[torch.Tensor, Any]:  # 重置
        obs, info = self._env.reset()  # 调用底层重置
        return self._flat_obs(obs), info  # 返回展平观测与信息

    def reset_by_idx(self, env_idx: Any = None) -> tuple[torch.Tensor, Any]:  # 按索引重置（单环境退化为整体重置）
        return self.reset()  # 单环境直接整体重置

    def state(self) -> torch.Tensor:  # skrl 的 state 接口：返回当前状态的展平观测
        obs = self._env._make_obs(render_cameras=False)  # 生成不含相机的观测
        return self._flat_obs(obs).squeeze(0)  # 展平并去掉批维

    def render(self, *args: Any, **kwargs: Any) -> Any:  # 渲染接口
        render_fn = getattr(self._env, "render", None)  # 取底层渲染方法
        return render_fn(*args, **kwargs) if render_fn is not None else None  # 有则调用

    def close(self) -> None:  # 关闭接口
        self._env.close()  # 关闭底层环境

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any]:  # 执行一步
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self._device)  # 转为设备张量
        if actions.ndim > 1 and actions.shape[0] == 1:  # 去掉单环境批维
            actions = actions[0]  # 取第一行
        obs, reward, terminated, truncated, info = self._env.step(actions, render_cameras=False)  # 训练不需要图像，跳过渲染
        reward = torch.as_tensor(reward, dtype=torch.float32, device=self._device).reshape(1, 1)  # 奖励转 (1,1)
        terminated = torch.as_tensor(terminated, dtype=torch.bool, device=self._device).reshape(1, 1)  # 终止转 (1,1)
        truncated = torch.as_tensor(truncated, dtype=torch.bool, device=self._device).reshape(1, 1)  # 截断转 (1,1)
        return self._flat_obs(obs), reward, terminated, truncated, info  # 返回 skrl 形状
