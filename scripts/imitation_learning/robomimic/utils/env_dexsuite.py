"""
This file contains the dexsuite environment wrapper that is used
to provide a standardized environment API for training policies and interacting
with metadata present in datasets.
"""
# 模块文档字符串：本文件包含 dexsuite 环境包装器，用于提供标准化的环境 API，
# 以便训练策略并与数据集中的元数据交互。

from copy import deepcopy  # 导入深拷贝
from typing import Any  # 导入 Any 类型

import dexsuite as ds  # 导入 dexsuite 主模块（环境工厂）
import numpy as np  # 导入 numpy
import torch  # 导入 PyTorch
from dexsuite.options import (  # 从 dexsuite.options 导入各配置类
    AABBOptions,  # AABB 包围盒配置
    ArmOptions,  # 机械臂配置
    CamerasOptions,  # 相机配置
    ControllerOptions,  # 控制器配置
    DynamicCamOptions,  # 动态相机配置
    LayoutOptions,  # 布局配置
    PoseOptions,  # 位姿配置
    RobotOptions,  # 机器人配置
    SimOptions,  # 仿真配置
    StaticCamOptions,  # 静态相机配置
)  # 结束导入
from dexsuite.utils import get_device  # 导入设备获取函数

import robomimic.envs.env_base as EB  # 导入 robomimic 环境基类模块

# Stock robomimic only defines types 1-3; DexSuite datasets are stamped with 4.
# 原生 robomimic 只定义 1-3 号环境类型；DexSuite 数据集使用 4 号标记。
if not hasattr(EB.EnvType, "DEXSUITE_TYPE"):  # 若 EnvType 还没有 DEXSUITE_TYPE
    EB.EnvType.DEXSUITE_TYPE = 4  # 为其添加值为 4 的枚举项


def _t2(x):  # 定义把二元序列转成二元 int 元组的辅助函数
    return (int(x[0]), int(x[1]))  # 返回两个 int 元组


def _t3(x):  # 定义把三元序列转成三元 float 元组的辅助函数
    return (float(x[0]), float(x[1]), float(x[2]))  # 返回三个 float 元组


def _t4(x):  # 定义把四元序列转成四元 float 元组的辅助函数
    return (float(x[0]), float(x[1]), float(x[2]), float(x[3]))  # 返回四个 float 元组


def _ctrl(d: dict) -> ControllerOptions:  # 定义从字典构造控制器配置的函数
    return ControllerOptions(name=d["name"], config=dict(d.get("config", {})))  # 用 name 与 config 构造并返回


def _aabb(d: dict) -> AABBOptions:  # 定义从字典构造 AABB 包围盒配置的函数
    return AABBOptions(min=_t3(d["min"]), max=_t3(d["max"]))  # 用 min 与 max 构造并返回


def _arm(d: dict) -> ArmOptions:  # 定义从字典构造机械臂配置的函数
    return ArmOptions(  # 构造并返回 ArmOptions
        manipulator=d["manipulator"],  # 机械臂型号
        gripper=d.get("gripper"),  # 夹爪型号（可选）
        manipulator_controller=_ctrl(d["manipulator_controller"]),  # 机械臂控制器
        gripper_controller=(  # 夹爪控制器
            _ctrl(d["gripper_controller"]) if d.get("gripper_controller") else None  # 存在则构造，否则 None
        ),  # 结束夹爪控制器
        workspace=(_aabb(d["workspace"]) if d.get("workspace") else None),  # 工作空间包围盒（可选）
    )  # 结束 ArmOptions


def _pose(d: dict | None) -> PoseOptions | None:  # 定义从字典构造位姿配置的函数
    if d is None:  # 若为空
        return None  # 返回 None
    return PoseOptions(  # 构造并返回 PoseOptions
        pos=_t3(d["pos"]),  # 位置
        yaw_rad=float(d.get("yaw_rad", 0.0)),  # 偏航角（弧度，默认 0）
        quat=(None if d.get("quat") is None else _t4(d["quat"])),  # 四元数（可选）
    )  # 结束 PoseOptions


def _layout(d: dict | None) -> LayoutOptions:  # 定义从字典构造布局配置的函数
    if d is None:  # 若为空
        return LayoutOptions()  # 返回默认布局
    return LayoutOptions(  # 构造并返回 LayoutOptions
        preset=d.get("preset"),  # 预设名
        params=dict(d.get("params", {})),  # 参数字典
        single=_pose(d.get("single")),  # 单臂位姿
        left=_pose(d.get("left")),  # 左臂位姿
        right=_pose(d.get("right")),  # 右臂位姿
    )  # 结束 LayoutOptions


def _cams(d: dict) -> CamerasOptions:  # 定义从字典构造相机配置的函数
    static = {  # 构造静态相机字典
        name: (  # 相机名为键
            val  # 若值已是字符串（预设名）则直接用
            if isinstance(val, str)  # 判断是否字符串
            else StaticCamOptions(  # 否则从字典构造静态相机配置
                pos=_t3(val["pos"]),  # 相机位置
                lookat=_t3(val["lookat"]),  # 注视点
                fov=float(val.get("fov", 55.0)),  # 视场角（默认 55）
                res=_t2(val.get("res", (224, 224))),  # 分辨率（默认 224x224）
            )  # 结束 StaticCamOptions
        )  # 结束值表达式
        for name, val in (d.get("static") or {}).items()  # 遍历静态相机项
    }  # 结束 static 字典

    dynamic = {  # 构造动态相机字典
        name: (  # 相机名为键
            val  # 若值已是字符串则直接用
            if isinstance(val, str)  # 判断是否字符串
            else DynamicCamOptions(  # 否则构造动态相机配置
                link=val.get("link"),  # 挂载连杆
                pos_offset=_t3(val.get("pos_offset", (0.0, 0.0, 0.0))),  # 位置偏移（默认零）
                quat_offset=_t4(val.get("quat_offset", (1.0, 0.0, 0.0, 0.0))),  # 四元数偏移（默认单位四元数）
                fov=float(val.get("fov", 60.0)),  # 视场角（默认 60）
                res=_t2(val.get("res", (224, 224))),  # 分辨率（默认 224x224）
            )  # 结束 DynamicCamOptions
        )  # 结束值表达式
        for name, val in (d.get("dynamic") or {}).items()  # 遍历动态相机项
    }  # 结束 dynamic 字典

    return CamerasOptions(  # 构造并返回 CamerasOptions
        static=static, dynamic=dynamic, modalities=tuple(d.get("modalities", ("rgb",)))  # 静态/动态相机与模态（默认 rgb）
    )  # 结束 CamerasOptions


def _extract_env_options(blob: dict) -> tuple[SimOptions, RobotOptions, CamerasOptions]:  # 定义从 blob 提取三类环境配置的函数
    opts = blob.get("options", blob)  # 取 options 段（无则用 blob 本身）
    s = opts["sim"]  # 取仿真配置段
    sim = SimOptions(  # 构造仿真配置
        control_hz=int(s["control_hz"]),  # 控制频率
        performance_mode=bool(s["performance_mode"]),  # 性能模式
        n_envs=int(s["n_envs"]),  # 并行环境数
        # rollouts run the physics the demonstrations were recorded with (some sets use 8 substeps, the default 2)
        # rollout 用演示录制时的物理参数（有些数据集用 8 个物理子步，默认 2）
        physics_substeps=int(s["physics_substeps"]) if s.get("physics_substeps") is not None else None,  # 物理子步数（可选）
        precision=str(s.get("precision", "32")),  # 精度（默认 32 位）
    )  # 结束 SimOptions
    r = opts["robot"]  # 取机器人配置段
    robot = RobotOptions(  # 构造机器人配置
        type_of_robot=r["type_of_robot"],  # 机器人类型
        single=_arm(r["single"]) if r.get("single") else None,  # 单臂配置（可选）
        left=_arm(r["left"]) if r.get("left") else None,  # 左臂配置（可选）
        right=_arm(r["right"]) if r.get("right") else None,  # 右臂配置（可选）
        layout=_layout(r.get("layout")),  # 布局配置
        visualize_tcp=bool(r.get("visualize_tcp", False)),  # 是否可视化 TCP
        visualize_aabb=bool(r.get("visualize_aabb", False)),  # 是否可视化包围盒
    )  # 结束 RobotOptions
    cameras = _cams(opts["cameras"])  # 构造相机配置
    return sim, robot, cameras  # 返回三类配置元组


def _to_numpy(x: Any):  # 定义张量转 numpy 的函数
    """torch.Tensor -> numpy; leave numpy as is."""  # 文档字符串：torch.Tensor 转 numpy；numpy 保持原样
    if isinstance(x, torch.Tensor):  # 若是张量
        return x.detach().cpu().numpy()  # detach 后转 numpy
    return x  # 否则原样返回


def _to_chw01(img: np.ndarray) -> np.ndarray:  # 定义图像转 CHW float32 [0,1] 的函数
    """
    Camera frames: convert to CHW float32 in [0,1]. No other magic.
    Accept HWC uint8 / float or CHW already.
    """
    # 文档字符串：相机帧转成 [0,1] 的 CHW float32，无其他处理。
    # 接受 HWC uint8/float 或已为 CHW 的输入。
    a = np.asarray(img)  # 转成 numpy 数组
    if a.ndim == 2:  # 若为灰度 HxW
        a = a[None, ...]  # 加通道维成 1xHxW
    elif a.ndim == 3 and a.shape[-1] in (1, 3, 4):  # 若为 HWC
        a = np.transpose(a, (2, 0, 1))  # 转置为 CHW
    elif a.ndim == 3 and a.shape[0] in (1, 3, 4):  # 若已为 CHW
        pass  # 不处理
    else:  # 其他形状
        raise ValueError(  # 抛值错误
            f"Unexpected image shape {a.shape} (expect HxW, HxWxC, or CxHxW)"  # 提示期望的形状
        )  # 结束异常

    if a.dtype == np.uint8:  # 若为 uint8
        a = a.astype(np.float32) / 255.0  # 转 float32 并除以 255
    else:  # 否则
        a = a.astype(np.float32, copy=False)  # 直接转 float32

    return a  # 返回处理后的数组


def _flatten_obs_dict(obs):  # 定义展平观测字典的函数
    """
    obs: nested dict of torch.Tensors from Dexsuite:
         { 'state': {...}, 'cameras': {'front': {'rgb': (H,W,C)}, ... } }
    Returns a flat dict with underscore-joined keys, numpy arrays.
    This function ensures that RGB images are converted to HWC format,
    as expected by robomimic's default processors.
    """
    # 文档字符串：obs 为 Dexsuite 返回的 torch.Tensor 嵌套字典：{ 'state': {...}, 'cameras': {'front': {'rgb': (H,W,C)}, ... } }。
    # 返回以连字符连接键的扁平字典（numpy 数组）。本函数确保 RGB 图像转为 HWC 格式（robomimic 默认处理器所需）。
    out = {}  # 初始化输出扁平字典

    def to_np(x):  # 定义嵌套的转 numpy 函数
        if torch.is_tensor(x):  # 若是张量
            return x.detach().cpu().numpy()  # detach 并转 numpy
        return np.asarray(x)  # 否则转 numpy 数组

    def is_hwc_image(a):  # 定义判断是否 HWC 图像的函数
        return (a.ndim == 3) and (a.shape[2] in (1, 3, 4))  # 3 维且最后一维为 1/3/4

    def is_chw_image(a):  # 定义判断是否 CHW 图像的函数
        return (a.ndim == 3) and (a.shape[0] in (1, 3, 4))  # 3 维且第一维为 1/3/4

    def add(prefix, v):  # 定义递归展开并加入输出的函数
        if isinstance(v, dict):  # 若值为字典
            for k, vv in v.items():  # 遍历子项
                add(f"{prefix}_{k}" if prefix else k, vv)  # 递归处理（有前缀则加下划线连接）
        else:  # 否则为叶子值
            a = to_np(v)  # 转 numpy
            key = prefix.replace("/", "_")  # 键中的斜杠替换为下划线

            if key.endswith("_rgb"):  # 若为 RGB 键
                # Robomimic's default processor expects HWC.
                # We must detect the format and convert if necessary.
                # robomimic 默认处理器期望 HWC；必须检测格式并按需转换。

                if is_chw_image(a):  # 若是 CHW (3,H,W)
                    # It's CHW (3, H, W), transpose to HWC (H, W, 3)
                    # 为 CHW (3,H,W)，转置为 HWC (H,W,3)
                    a = np.transpose(a, (1, 2, 0))  # 转置
                elif is_hwc_image(a):  # 若已是 HWC
                    # It's already HWC, do nothing
                    # 已是 HWC，不处理
                    pass  # 跳过
                elif a.ndim == 2:  # 若为灰度
                    # Grayscale image, add channel dim
                    # 灰度图，加通道维
                    a = a[..., None]  # 加通道维
                else:  # 其他形状
                    raise ValueError(  # 抛值错误
                        f"Unexpected image shape {a.shape} for key {key}"  # 提示形状与键
                    )  # 结束异常

                # Now 'a' is guaranteed to be HWC (or HW1)
                # 现在 a 必为 HWC（或 HW1）
                if a.dtype != np.float32:  # 若 dtype 非 float32
                    a = a.astype(np.float32)  # 转 float32

                if a.max() > 1.01:  # 若数值范围超过 [0,1]（即 [0,255]）
                    a = a / 255.0  # 除以 255 归一化

                out[key] = a  # 写入输出（a 为 HWC）

            else:  # 非 RGB 图像
                # Not an RGB image, just convert type and add
                # 非 RGB 图像，仅转换类型并加入
                if a.dtype != np.float32 and np.issubdtype(a.dtype, np.number):  # 若是数值型且非 float32
                    a = a.astype(np.float32)  # 转 float32
                out[key] = a  # 写入输出

    for top in ("state", "cameras"):  # 先处理 state 与 cameras 两大顶层键
        if top in obs:  # 若存在
            add(top, obs[top])  # 展开加入

    for k, v in obs.items():  # 再遍历其余顶层键
        if k not in ("state", "cameras"):  # 跳过已处理的 state/cameras
            add(k, v)  # 展开加入

    return out  # 返回扁平字典


class EnvDexsuite(EB.EnvBase):  # 定义 DexSuite 环境包装类，继承 robomimic 环境基类
    def __init__(  # 定义初始化方法
        self,  # 实例自身
        env_name: str,  # 环境名
        render: bool = False,  # 是否渲染
        render_offscreen: bool = False,  # 是否离屏渲染
        use_image_obs: bool = False,  # 是否用图像观测
        use_depth_obs: bool = False,  # 是否用深度观测
        **env_config: Any,  # 其余环境配置
    ):  # 初始化开始
        super().__init__(  # 调用父类初始化
            env_name,  # 环境名
            render,  # 渲染标志
            render_offscreen,  # 离屏渲染标志
            use_image_obs,  # 图像观测标志
            use_depth_obs,  # 深度观测标志
            **env_config,  # 展开环境配置
        )  # 结束父类调用

        self._init_kwargs = deepcopy(env_config)  # 深拷贝保存初始环境配置
        self._env_name = env_name  # 保存环境名
        self._device = get_device()  # 获取计算设备

        self._env_config = env_config  # 保存环境配置
        self._task = env_config.get("task", env_name)  # 取任务名（缺省用环境名）
        self._sim_opts, self._robot_opts, self._cam_opts = _extract_env_options(  # 提取仿真/机器人/相机三类配置
            env_config  # 传入环境配置
        )  # 结束提取

        self._render_mode = (  # 计算渲染模式
            "human"  # 若 render 为真则 human
            if render  # 判断 render
            else "rgb_array"  # 否则若离屏或图像观测则 rgb_array
            if render_offscreen or use_image_obs  # 判断离屏/图像观测
            else None  # 否则无渲染
        )  # 结束计算

        self._env = ds.make(  # 用 dexsuite 工厂创建底层环境
            self._task,  # 任务名
            sim=self._sim_opts,  # 仿真配置
            robot=self._robot_opts,  # 机器人配置
            cameras=self._cam_opts,  # 相机配置
            render_mode=self._render_mode,  # 渲染模式
        )  # 结束创建

        self._action_dim = int(self._env.action_space.shape[0])  # 取动作空间维度

        self._last_obs_raw = None  # 最近原始观测（torch 嵌套字典）
        self._last_obs_np: dict | None = None  # 最近 numpy 扁平观测
        self._last_reward: float | None = None  # 最近奖励
        self._last_done: bool | None = None  # 最近终止标志
        self._last_success: bool = False  # 最近成功标志

    def step(self, action):  # 定义环境步进方法
        if isinstance(action, np.ndarray):  # 若动作是 numpy 数组
            act_t = torch.from_numpy(action).to(self._device, dtype=torch.float32)  # 转张量、移到设备、转 float32
        elif torch.is_tensor(action):  # 若动作是张量
            act_t = action.to(self._device, dtype=torch.float32)  # 移到设备、转 float32
        else:  # 其他类型
            raise TypeError(  # 抛类型错误
                f"action must be np.ndarray or torch.Tensor, got {type(action)}"  # 提示动作类型要求
            )  # 结束异常

        obs_t, reward_t, terminated_t, truncated_t, info = self._env.step(act_t)  # 调用底层环境步进，解包观测/奖励/终止/截断/信息

        self._last_obs_raw = obs_t  # 保存原始观测

        self._last_reward = float(reward_t.item())  # 保存奖励为 float
        done = bool(terminated_t.item() or truncated_t.item())  # 终止或截断即视为 done
        self._last_done = done  # 保存 done

        succ = info.get("success", False)  # 从信息取 success 标志
        self._last_success = bool(succ.item()) if torch.is_tensor(succ) else bool(succ)  # 张量则取 item，否则转布尔保存

        self._last_obs_np = _flatten_obs_dict(obs_t)  # 展平观测并缓存
        return self._last_obs_np, self._last_reward, done, info  # 返回观测/奖励/done/信息

    def reset(self):  # 定义重置方法
        self._last_done = None  # 清空 done
        self._last_success = False  # 重置成功标志
        self._last_reward = None  # 清空奖励
        obs_t, _ = self._env.reset()  # 调用底层环境重置（忽略第二返回值）
        obs_np = _flatten_obs_dict(obs_t)  # 展平观测
        self._last_obs_np = obs_np  # 缓存观测
        return obs_np  # 返回观测

    def render(self, mode="human", height=None, width=None, camera_name=None):  # 定义渲染方法
        img = self._last_obs_np.get("cameras_front_rgb")  # 取缓存的前置相机 RGB 帧

        if img is None:  # 若无帧
            return None  # 返回 None

        arr = np.asarray(img)  # 转 numpy 数组
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):  # 若为 CHW
            arr = np.transpose(arr, (1, 2, 0))  # 转置为 HWC

        if arr.dtype != np.uint8:  # 若非 uint8
            if arr.max() <= 1.0 and arr.min() >= 0.0:  # 若数值在 [0,1]
                arr = (arr * 255.0).astype(np.uint8)  # 乘 255 转 uint8
            else:  # 否则
                arr = np.clip(arr, 0, 255).astype(np.uint8)  # 裁剪到 [0,255] 转 uint8

        if height is not None and width is not None:  # 若指定了目标尺寸
            H, W = int(height), int(width)  # 转整数高度/宽度
            if (arr.shape[0], arr.shape[1]) != (H, W):  # 若尺寸不符
                yy = np.linspace(0, arr.shape[0] - 1, H).astype(np.int64)  # 目标行索引
                xx = np.linspace(0, arr.shape[1] - 1, W).astype(np.int64)  # 目标列索引
                arr = arr[yy][:, xx]  # 最近邻缩放

        return arr  # 返回帧

    def get_observation(self, obs=None):  # 定义获取观测的方法
        if obs is None:  # 若未传观测
            if self._last_obs_np is None:  # 若无缓存观测
                raise RuntimeError(  # 抛运行时错误
                    "No cached observation; call reset() or step() first."  # 提示先调用 reset/step
                )  # 结束异常
            return self._last_obs_np  # 返回缓存观测
        return _flatten_obs_dict(obs)  # 展平传入的观测并返回

    def get_reward(self):  # 定义获取奖励的方法
        return 0.0 if self._last_reward is None else float(self._last_reward)  # 无奖励返回 0，否则返回 float

    def is_done(self):  # 定义判断是否结束的方法
        return bool(self._last_done) if self._last_done is not None else False  # 未记录则 False，否则转布尔

    def is_success(self):  # 定义判断是否成功的方法
        return {"task": bool(self._last_success)}  # 返回以 task 为键的成功字典

    @property  # 属性装饰器
    def action_dimension(self):  # 定义动作维度属性
        return self._action_dim  # 返回动作维度

    @property  # 属性装饰器
    def name(self):  # 定义名称属性
        return self._env_name  # 返回环境名

    @property  # 属性装饰器
    def type(self):  # 定义类型属性
        return EB.EnvType.DEXSUITE_TYPE  # 返回 DexSuite 类型枚举

    @property  # 属性装饰器
    def version(self):  # 定义版本属性
        return "dexsuite-0"  # 返回版本字符串

    def serialize(self):  # 定义序列化方法
        return dict(  # 返回序列化字典
            env_name=self.name, type=self.type, env_kwargs=deepcopy(self._init_kwargs)  # 名称、类型与深拷贝的初始配置
        )  # 结束字典

    @property  # 属性装饰器
    def rollout_exceptions(self):  # 定义 rollout 异常类型属性
        return tuple()  # 返回空元组（无特定异常）

    @property  # 属性装饰器
    def base_env(self):  # 定义底层环境属性
        return self._env  # 返回底层 dexsuite 环境

    def reset_to(self, state):  # 定义复位到某状态的方法
        raise NotImplementedError("Dexsuite reset_to is not supported")  # 不支持则抛未实现错误

    def get_state(self):  # 定义获取状态的方法
        return {}  # 返回空字典（未实现）

    def get_goal(self):  # 定义获取目标的方法
        raise NotImplementedError  # 抛未实现错误

    def set_goal(self, **kwargs):  # 定义设置目标的方法
        raise NotImplementedError  # 抛未实现错误

    def create_for_data_processing(self):  # 定义数据处理专用创建方法
        raise NotImplementedError  # 抛未实现错误
