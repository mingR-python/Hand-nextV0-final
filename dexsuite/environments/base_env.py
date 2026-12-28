"""Base environment implementation and action validation helpers."""
# 模块文档字符串：基础环境实现与动作校验辅助函数

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from collections.abc import Sequence  # 序列抽象基类，用于类型标注 env_idx 参数
from typing import Any  # 任意类型占位符

import genesis as gs  # Genesis 物理仿真引擎
import gymnasium as gym  # 强化学习环境接口标准库
import torch  # PyTorch 张量计算库
from gymnasium import spaces  # 动作/观测空间定义

from dexsuite.core.camera import CameraSystem  # 相机系统，负责挂载与渲染相机
from dexsuite.core.robots.factory import make_robot_from_options  # 根据配置创建机器人
from dexsuite.models.arena import Arena  # 场景竞技场（地面、桌台等静态物体）
from dexsuite.options import (  # 配置选项数据类
    CamerasOptions,  # 相机配置
    RobotOptions,  # 机器人配置
    SimOptions,  # 仿真配置
)
from dexsuite.utils import dict_to_space, get_device, set_n_envs  # 工具：字典转空间、取设备、设置并行环境数
from dexsuite.utils.attached_dynamics import prepare_attached_dynamics  # 准备附着动力学（被抓物体随机器人联动）
from dexsuite.utils.status import building, show_action_terms, show_intro_env  # 终端进度/信息展示工具
from dexsuite.utils.viewer_utils import set_viewer_shadows  # 设置交互视口是否显示阴影
from dexsuite.utils.workspace_utils import (  # 工作空间相关工具
    compute_world_aabb_from_options,  # 根据配置计算工作空间 AABB 包围盒
    draw_workspace_corners,  # 在场景中绘制工作空间角点
)


class BaseEnv(gym.Env):  # 基础环境类，继承 gymnasium.Env 接口
    """Base environment that takes component dataclasses directly."""
    # 类文档字符串：直接接收组件数据类配置的基础环境

    VIEWER_SHADOWS: bool = True  # 类属性：交互视口是否渲染阴影（False 仅隐藏视口阴影，相机图像仍保留阴影）

    def __init__(  # 构造函数，初始化环境
        self,
        *,
        robot_options: RobotOptions,  # 机器人配置（关键字参数）
        cameras_options: CamerasOptions,  # 相机配置
        sim_options: SimOptions,  # 仿真配置
        render_mode: str | None = None,  # 渲染模式（"human" 等），默认无
        camera_gui: bool | dict[str, bool] | None = None,  # 相机 GUI 显示开关
        sim_dt: float | None = None,  # 仿真时间步长（秒）
        substeps: int | None = None,  # 子步数，默认由配置决定
        horizon: int | None = None,  # 回合最大步数（截断长度）
        seed: int | None = None,  # 随机种子
        **scene_kw,  # 其余透传给 Genesis Scene 的关键字参数
    ):
        """Build a Genesis-backed DexSuite environment."""
        # 方法文档字符串：构建一个基于 Genesis 的 DexSuite 环境
        if seed is not None:  # 若提供了随机种子
            torch.manual_seed(seed)  # 设置 PyTorch 随机种子以保证可复现

        self.sim_options = sim_options  # 保存仿真配置
        self.robot_options = robot_options  # 保存机器人配置
        self.cameras_options = cameras_options  # 保存相机配置
        self.device = get_device()  # 获取计算设备（cuda 或 cpu）

        self.sim_dt = float(sim_dt)  # 保存仿真时间步长（秒，转 float）
        self.substeps = int(sim_options.physics_substeps or substeps or 1)  # 计算子步数：优先配置、其次参数、默认 1
        self.horizon = horizon  # 保存回合最大步数
        self.n_envs = int(self.sim_options.n_envs)  # 并行环境数量
        self.control_dt = 1.0 / float(self.sim_options.control_hz)  # 控制周期（秒）= 1/控制频率
        self._n_phys_per_ctrl = max(1, round(self.control_dt / self.sim_dt))  # 每个控制周期内的物理步数
        self.render_mode = render_mode  # 保存渲染模式
        set_n_envs(self.n_envs)  # 向全局注册并行环境数量

        show_intro_env(  # 打印环境初始化信息横幅
            robot_options=self.robot_options,  # 传入机器人配置
            sim=self.sim_options,  # 传入仿真配置
            render_mode=self.render_mode,  # 传入渲染模式
            sim_dt=self.sim_dt,  # 传入仿真时间步长
            substeps=self.substeps,  # 传入子步数
        )

        self.scene = gs.Scene(  # 创建 Genesis 场景
            gs.options.SimOptions(dt=self.sim_dt, substeps=self.substeps),  # 用时间步长和子步数构造仿真选项
            show_viewer=(self.render_mode == "human"),  # 仅 human 模式显示交互视口
            vis_options=gs.options.VisOptions(show_world_frame=False),  # 可视化选项：不显示世界坐标系
            **scene_kw,  # 透传额外场景参数
        )

        with building("Initializing Scene Entities"):  # 上下文：在终端显示"初始化场景实体"进度
            self.arena = Arena(self.scene)  # 创建竞技场（地面/桌台等静态环境）

            self.robot = make_robot_from_options(  # 根据配置创建机器人
                robot_options=self.robot_options,  # 传入机器人配置
                scene=self.scene,  # 传入场景
            )

            self._workspace_aabbs = compute_world_aabb_from_options(  # 计算工作空间 AABB 包围盒字典
                self.robot_options,  # 传入机器人配置
                self.device,  # 传入计算设备
            )

            self.world_aabb = self._workspace_aabbs["union"]  # 取"并集"键作为整体工作空间包围盒

            if self.robot_options.visualize_aabb and self.world_aabb is not None:  # 若开启 AABB 可视化且包围盒存在
                draw_workspace_corners(self.scene, self.world_aabb, radius=0.01)  # 绘制工作空间角点

            self.camera_sys = CameraSystem(  # 创建相机系统
                self.scene,  # 传入场景
                self.robot,  # 传入机器人
                cam_options=self.cameras_options,  # 传入相机配置
                gui=camera_gui,  # 传入 GUI 显示开关
            )

            self._built = False  # 标记物理场景尚未构建
            self._setup_scene()  # 调用子类场景搭建钩子
            self.camera_sys.create()  # 创建相机实体

        with building("Building Physics Scene"):  # 上下文：在终端显示"构建物理场景"进度
            prepare_attached_dynamics(self.scene)  # 准备附着动力学
            if self.n_envs > 1:  # 若并行环境数大于 1
                self.scene.build(n_envs=self.n_envs, env_spacing=(3.0, 3.0))  # 以指定间距构建多个并行环境
            else:  # 单环境
                self.scene.build()  # 构建单个场景
            if not self.VIEWER_SHADOWS:  # 若关闭阴影
                set_viewer_shadows(self.scene, False)  # 设置视口不显示阴影

        with building("Finalizing Controllers & API"):  # 上下文：在终端显示"收尾控制器与 API"进度
            self.camera_sys.mount()  # 挂载相机
            self.robot.install_pd()  # 为机器人安装 PD 控制器
            self._built = True  # 标记构建完成
            self._act_dim = int(self.robot._act_dim)  # 记录动作维度

            self._init_action_state()  # 初始化动作状态张量
            self._on_episode_start(envs_idx=None)  # 调用回合开始钩子
            self.robot.reset()  # 复位机器人到初始姿态
            self._scene_step_with_robot_hooks()  # 执行一步场景仿真（含机器人前后钩子）
            self._render_mode = render_mode  # 记录渲染模式
            self.action_space = self.robot.action_space  # 从机器人获取动作空间
            self.observation_space = self._build_obs_space()  # 构建观测空间

        show_action_terms(self.robot._layout)  # 打印动作各项含义说明

    def _init_action_state(self) -> None:  # 初始化动作相关张量
        action_shape = (  # 计算动作张量形状
            self._act_dim if self.n_envs == 1 else (self.n_envs, self._act_dim)  # 单环境为 (D,)，多环境为 (n_envs, D)
        )
        self._current_action = torch.zeros(  # 当前动作张量，初始为零
            action_shape,  # 使用上面计算的形状
            dtype=torch.float32,  # 浮点 32 位
            device=self.device,  # 放在计算设备上
        )
        self._last_action = torch.zeros_like(self._current_action)  # 上一动作张量，与当前动作同形状同类型
        self._t = torch.zeros(self.n_envs, dtype=torch.int64, device=self.device)  # 每个环境的时间步计数（int64）

    def get_workspace_aabbs(self) -> dict[str, Any]:  # 获取工作空间包围盒信息
        """Return workspace AABB info dict with keys: union, left, right, overlap."""
        # 方法文档字符串：返回键为 union、left、right、overlap 的工作空间 AABB 信息字典
        return self._workspace_aabbs  # 返回保存的工作空间 AABB 字典

    def reset(self, *, seed: int | None = None, options: Any | None = None):  # 复位所有环境并返回初始观测
        """Reset all environments and return the initial observation."""
        # 方法文档字符串：复位所有环境并返回初始观测
        del options  # 显式丢弃 options 参数（gymnasium 接口占位，未使用）
        if seed is not None:  # 若提供了随机种子
            torch.manual_seed(seed)  # 设置 PyTorch 随机种子
        self.scene.reset()  # 复位物理场景
        self._on_episode_start(envs_idx=None)  # 调用回合开始钩子
        self.robot.reset()  # 复位机器人
        self._scene_step_with_robot_hooks()  # 执行一步场景仿真
        self._t = torch.zeros(self.n_envs, dtype=torch.int64, device=self.device)  # 清零时间步计数
        self._current_action.zero_()  # 清零当前动作
        self._last_action.zero_()  # 清零上一动作
        return self._make_obs(), {}  # 返回初始观测和空信息字典

    def reset_env_idx(  # 复位部分环境（并行）或整个场景
        self,
        env_idx: torch.Tensor | Sequence[int] | None = None,  # 要复位的环境索引（张量或序列），None 表示全部
        *,
        seed: int | None = None,  # 随机种子
    ):
        """Reset a subset of envs (parallelized) or the whole scene (single env or None).

        Returns (obs, info_like).
        """
        # 方法文档字符串：复位部分环境（并行化）或整个场景（单环境或 None），返回 (obs, info_like)
        if not self._built:  # 若场景尚未构建
            raise RuntimeError("Environment not built. Call reset() first.")  # 报错提示先调用 reset()
        if seed is not None:  # 若提供了随机种子
            torch.manual_seed(seed)  # 设置 PyTorch 随机种子

        if self.n_envs == 1 or env_idx is None:  # 单环境或未指定索引（复位全部）
            self.scene.reset()  # 复位整个场景
            self._on_episode_start(envs_idx=None)  # 调用回合开始钩子（全部环境）
            self.robot.reset()  # 复位机器人
            self._scene_step_with_robot_hooks()  # 执行一步场景仿真
            self._t.zero_()  # 清零时间步计数
            self._current_action.zero_()  # 清零当前动作
            self._last_action.zero_()  # 清零上一动作
            return self._make_obs(), {}  # 返回观测和空信息字典

        env_idx_t = torch.as_tensor(env_idx, dtype=torch.long, device=self.device).view(-1)  # 索引转为设备上的长整型一维张量
        if not ((env_idx_t >= 0) & (env_idx_t < self.n_envs)).all().item():  # 检查是否有越界索引
            raise ValueError(  # 有越界则抛异常
                f"env_idx {env_idx_t.tolist()} out of range [0, {self.n_envs})",  # 报错信息含越界索引和合法范围
            )

        self._on_episode_start(envs_idx=env_idx_t)  # 对指定索引环境调用回合开始钩子
        self.robot.reset(env_idx_t)  # 复位指定索引的机器人
        self._scene_step_with_robot_hooks()  # 执行一步场景仿真
        self._t[env_idx_t] = 0  # 清零指定环境时间步
        self._current_action[env_idx_t] = 0.0  # 清零指定环境当前动作
        self._last_action[env_idx_t] = 0.0  # 清零指定环境上一动作
        return self._make_obs(), {}  # 返回观测和空信息字典

    def step(self, action, *, render_cameras: bool = True):  # 执行一步控制，按需在观测中附带相机图像
        """执行一步控制，按需在观测中附带相机图像。"""
        # 方法文档字符串：执行一步控制，按需在观测中附带相机图像
        action = validate_action_input(  # 校验并规范化动作输入
            action,  # 原始动作
            self._act_dim,  # 动作维度
            self.n_envs,  # 环境数量
            device=self.device,  # 计算设备
        )
        self._current_action.copy_(action.detach())  # 将校验后的动作拷贝到当前动作张量

        action_for_robot = action if self.n_envs > 1 else action.unsqueeze(0)  # 单环境时补一维以适配机器人接口
        self.robot.apply_action_validated(action_for_robot)  # 将动作应用到机器人
        self._step()  # 调用子类自定义的控制步钩子

        for _ in range(self._n_phys_per_ctrl):  # 循环执行一个控制周期内的物理子步
            self._scene_step_with_robot_hooks()  # 每步推进场景仿真

        obs = self._make_obs(render_cameras=render_cameras)  # 生成观测
        reward = self._compute_reward(obs)  # 计算奖励
        self._t += 1  # 时间步加一

        success = torch.as_tensor(  # 将成功标志转为布尔张量
            self._is_success(obs),  # 调用成功判定
            dtype=torch.bool,  # 布尔类型
            device=self.device,  # 放在计算设备上
        )
        failure_mask = torch.as_tensor(  # 将失败掩码转为布尔张量
            self._is_failure(obs),  # 调用失败判定
            dtype=torch.bool,  # 布尔类型
            device=self.device,  # 放在计算设备上
        )

        failure = (~success) & failure_mask  # 真正的失败 = 未成功且满足失败条件
        terminated = success | failure  # 终止 = 成功或失败

        if self.horizon is None:  # 若未设置回合长度上限
            truncated = torch.zeros_like(  # 截断标志全为 False
                terminated,  # 与终止同形状
                dtype=torch.bool,  # 布尔类型
                device=self.device,  # 放在计算设备上
            )
        else:  # 设置了回合长度上限
            truncated = (self._t >= self.horizon).to(  # 时间步达到上限则截断
                device=self.device,  # 放在计算设备上
                dtype=torch.bool,  # 布尔类型
            )

        info = self._get_info(obs)  # 获取附加信息字典
        info.setdefault("success", success)  # 写入成功标志
        info.setdefault("failure", failure)  # 写入失败标志
        info.setdefault("terminated", terminated)  # 写入终止标志
        info.setdefault("truncated", truncated)  # 写入截断标志

        action_for_last = action.detach().to(device=self._last_action.device)  # 准备存入"上一动作"的拷贝
        reset_mask = terminated | truncated  # 需要复位的环境掩码 = 终止或截断
        info["needs_reset"] = reset_mask  # 写入需要复位的掩码
        if reset_mask.any().item():  # 若存在需要复位的环境
            if self.n_envs == 1:  # 单环境
                obs, _ = self.reset_env_idx(None)  # 复位整个场景并取回观测
            else:  # 多环境
                reset_idx = reset_mask.nonzero(as_tuple=False).squeeze(-1)  # 取需要复位的环境索引
                obs, _ = self.reset_env_idx(reset_idx)  # 复位这些环境并取回观测
                keep_idx = (~reset_mask).nonzero(as_tuple=False).squeeze(-1)  # 取不需要复位的环境索引
                if keep_idx.numel() > 0:  # 若仍有保留的环境
                    self._last_action[keep_idx] = action_for_last[keep_idx]  # 仅更新保留环境的上一动作
        else:  # 无环境需要复位
            self._last_action.copy_(action_for_last)  # 全部更新上一动作

        return obs, reward, terminated, truncated, info  # 返回观测、奖励、终止、截断、信息

    def render(self, mode: str = "human") -> dict[str, torch.Tensor] | None:  # 渲染环境
        """Render the environment.

        Args:
            mode (str): The mode to render with.
                - "human": Render to the interactive viewer. This is typically
                handled automatically while stepping when render_mode is "human".
                Calling this manually has no effect.
                - "rgb_array": Returns a dictionary of images from all
                attached cameras.

        Returns:
            A dictionary mapping camera names to rendered (H, W, C) image
            tensors if mode is "rgb_array" and cameras exist. Returns None if
            mode is "human" or if no cameras are available.

        Raises:
            ValueError: If an unsupported render mode is requested.
        """
        # 方法文档字符串：渲染环境；human 模式渲染到交互视口，rgb_array 模式返回各相机图像字典，非法模式抛 ValueError
        if mode == "human":  # human 模式
            return None  # 手动调用无效果，返回 None
        if mode == "rgb_array":  # rgb_array 模式
            if self.camera_sys and self.camera_sys.num_cameras > 0:  # 相机系统存在且相机数量大于 0
                return self.camera_sys.render_all()  # 返回所有相机渲染图像字典
            return None  # 无相机则返回 None
        raise ValueError(  # 不支持的模式
            f"Unknown render mode: '{mode}'. "  # 报错信息：未知渲染模式
            "Supported modes are 'human' and 'rgb_array'.",  # 提示支持的两种模式
        )

    def close(self) -> None:  # 关闭环境并释放资源
        """Stop the viewer and release the Genesis scene, renderer included.

        The scene is torn down here rather than whenever the garbage collector gets to it: an old env's renderer
        freed later terminates the EGL display that a live env's cameras still use (EGL_NOT_INITIALIZED). Safe to
        call more than once; the env cannot be used after it.
        """
        # 方法文档字符串：停止视口并释放 Genesis 场景（含渲染器），此处主动销毁以避免 GC 延迟释放导致 EGL 冲突，可重复调用
        if getattr(self, "_closed", False):  # 若已关闭
            return  # 直接返回避免重复关闭
        self._closed = True  # 标记为已关闭
        if self.scene.viewer:  # 若存在视口
            self.scene.viewer.stop()  # 停止视口
        self.scene.destroy()  # 销毁场景

    def _scene_step_with_robot_hooks(self) -> None:  # 执行一步场景仿真并调用机器人前后钩子
        before = getattr(self.robot, "before_scene_step", None)  # 获取机器人"场景步进前"钩子
        if callable(before):  # 若钩子可调用
            before()  # 调用步进前钩子
        self.scene.step()  # 推进一步物理仿真
        after = getattr(self.robot, "after_scene_step", None)  # 获取机器人"场景步进后"钩子
        if callable(after):  # 若钩子可调用
            after()  # 调用步进后钩子

    def _setup_scene(self) -> None:  # 场景搭建钩子（子类可覆写）
        pass  # 默认不做任何事

    def _step(self) -> None:  # 控制步钩子（子类可覆写）
        pass  # 默认不做任何事

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子（子类可覆写）
        pass  # 默认不做任何事

    def _get_extra_obs(self) -> dict[str, Any]:  # 额外观测钩子（子类可覆写）
        return {}  # 默认返回空字典

    def _compute_reward(self, _obs) -> torch.Tensor:  # 奖励计算钩子（子类可覆写）
        return torch.tensor(  # 默认返回全零奖励
            [0.0] * self.n_envs,  # 每个环境一个 0.0
            dtype=torch.float32,  # 浮点 32 位
            device=self.device,  # 放在计算设备上
        )

    def _get_info(self, _obs) -> dict[str, Any]:  # 附加信息钩子（子类可覆写）
        return {  # 默认返回回合信息
            "episode": {"step": self._t, "horizon": self.horizon},  # 含当前步数和回合长度上限
        }

    def _is_success(self, _obs) -> torch.Tensor:  # 成功判定钩子（子类可覆写）
        return torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)  # 默认全 False

    def _is_failure(self, _obs) -> torch.Tensor:  # 失败判定钩子（子类可覆写）
        return torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)  # 默认全 False

    def _build_obs_space(self) -> spaces.Dict:  # 构建观测空间
        proto_state = self.robot.get_obs()  # 获取机器人观测原型（用于推导空间）
        extra = self._get_extra_obs() or {}  # 获取额外观测（无则空字典）
        if extra:  # 若有额外观测
            proto_state.setdefault("other", {}).update(extra)  # 合并进 "other" 子字典

        proto_state.setdefault("other", {})["action"] = self._last_action  # 写入动作占位
        proto_state["other"]["last_action"] = self._last_action.clone()  # 写入上一动作占位
        state_space = dict_to_space(proto_state)  # 将状态原型字典转为观测空间
        cams_space_dict = self.camera_sys.obs_space()  # 获取相机观测空间字典
        cameras_space = spaces.Dict(cams_space_dict)  # 包装成相机观测空间
        return spaces.Dict(state=state_space, cameras=cameras_space)  # 返回包含状态和相机的总观测空间

    def _make_obs(self, *, render_cameras: bool = True) -> dict[str, Any]:  # 生成一次观测
        state = self.robot.get_obs()  # 获取机器人当前状态观测

        extras = self._get_extra_obs() or {}  # 获取额外观测
        for k, v in extras.items():  # 遍历额外观测项
            tensor = v if torch.is_tensor(v) else torch.as_tensor(v, device=self.device)  # 非张量则转为设备上的张量
            state.setdefault("other", {})[k] = tensor  # 写入状态 "other" 子字典

        state.setdefault("other", {})["action"] = self._current_action.clone()  # 写入当前动作拷贝
        state.setdefault("other", {})["last_action"] = self._last_action.clone()  # 写入上一动作拷贝

        cameras = self.camera_sys.render_all() if render_cameras else {}  # 按需渲染相机图像，否则空字典
        return {"state": state, "cameras": cameras}  # 返回状态与相机图像组合的观测

    def _is_tcp_outside_workspace(self, obs) -> torch.Tensor:  # 判断工具中心点（TCP）是否在工作空间外
        """Return (n_envs,) bool: True where tool center point (TCP) is outside the world AABB (robot's workspace)."""
        # 方法文档字符串：返回形状 (n_envs,) 的布尔张量，True 表示 TCP 在工作空间 AABB 之外
        if (  # 判断是否为双臂机器人（同时存在左右臂）
            hasattr(self.robot, "left")  # 机器人有左臂
            and hasattr(self.robot, "right")  # 且机器人有右臂
            and "left" in obs["state"]  # 且观测状态中含左臂
            and "right" in obs["state"]  # 且观测状态中含右臂
        ):
            left_inside = self.world_aabb.contains(  # 判断左臂 TCP 是否在包围盒内
                obs["state"]["left"]["gripper"]["tcp_pos"],  # 左臂夹爪 TCP 位置
            )
            right_inside = self.world_aabb.contains(  # 判断右臂 TCP 是否在包围盒内
                obs["state"]["right"]["gripper"]["tcp_pos"],  # 右臂夹爪 TCP 位置
            )
            return ~(left_inside & right_inside)  # 任一臂在包围盒外即返回 True（取反并集）

        inside = self.world_aabb.contains(obs["state"]["gripper"]["tcp_pos"])  # 单臂：判断夹爪 TCP 是否在包围盒内
        return ~inside  # 在包围盒外返回 True

def validate_action_input(  # 校验并规范化传入 step() 的动作
    action,  # 原始动作输入
    action_dim: int,  # 期望动作维度
    n_envs: int,  # 并行环境数量
    *,
    device: torch.device,  # 目标计算设备
) -> torch.Tensor:  # 返回规范化后的动作张量
    """Validate and normalize actions passed to env.step().

    DexSuite uses a flat action vector (single: (D,), batched: (n_envs, D)).

    This function is intentionally permissive at the boundary:
    - Accepts torch tensors, numpy arrays, and Python sequences.
    - Casts to float32 and moves to the environment device.
    - For batched envs, a single (D,) action is broadcast to (n_envs, D).
    """
    # 函数文档字符串：校验并规范化动作；接受张量/数组/序列，转 float32 并移到设备，多环境时广播单条动作
    if torch.is_tensor(action):  # 若输入已是张量
        action_t = action  # 直接使用
    else:  # 否则（数组或序列）
        action_t = torch.as_tensor(action, dtype=torch.float32, device=device)  # 转为设备上的 float32 张量

    if action_t.dtype != torch.float32:  # 若类型不是 float32
        action_t = action_t.to(dtype=torch.float32)  # 转为 float32
    if action_t.device != device:  # 若不在目标设备上
        action_t = action_t.to(device=device)  # 移到目标设备

    if n_envs == 1:  # 单环境
        return _validate_single_action_input(action_t, action_dim)  # 走单环境校验
    return _validate_batched_action_input(action_t, action_dim, n_envs)  # 否则走多环境校验


def _validate_single_action_input(  # 校验单环境动作输入
    action_t: torch.Tensor,  # 待校验动作张量
    action_dim: int,  # 期望动作维度
) -> torch.Tensor:  # 返回校验后的动作张量
    if action_t.ndim == 1:  # 一维向量
        if action_t.numel() != action_dim:  # 长度不符
            raise ValueError(  # 抛异常
                f"Expected action len {action_dim}, got {action_t.numel()}",  # 报错信息含期望与实际长度
            )
        return action_t  # 校验通过，原样返回
    if action_t.ndim == 2:  # 二维（批处理形式）
        if action_t.shape != (1, action_dim):  # 形状必须是 (1, D)
            raise ValueError(  # 抛异常
                f"Single env expects shape (1,{action_dim}), got {tuple(action_t.shape)}",  # 报错信息含期望与实际形状
            )
        return action_t[0]  # 取出第一条动作返回
    raise ValueError(  # 其他维度不支持
        f"Single env expects (D,) or (1,D); got ndim={action_t.ndim}",  # 报错信息含实际维度数
    )


def _validate_batched_action_input(  # 校验多环境动作输入
    action_t: torch.Tensor,  # 待校验动作张量
    action_dim: int,  # 期望动作维度
    n_envs: int,  # 并行环境数量
) -> torch.Tensor:  # 返回校验后的动作张量
    if action_t.ndim == 1 and action_t.numel() == action_dim:  # 一条 (D,) 动作
        return action_t.view(1, action_dim).repeat(n_envs, 1)  # 广播为 (n_envs, D)
    if action_t.ndim == 2 and action_t.shape == (1, action_dim):  # 形状 (1, D)
        return action_t.repeat(n_envs, 1)  # 重复 n_envs 次为 (n_envs, D)
    if action_t.ndim != 2 or action_t.shape != (n_envs, action_dim):  # 形状不是 (n_envs, D)
        raise ValueError(  # 抛异常
            f"Batched env expects {(n_envs, action_dim)}, got {tuple(action_t.shape)}",  # 报错信息含期望与实际形状
        )
    return action_t  # 校验通过，原样返回
