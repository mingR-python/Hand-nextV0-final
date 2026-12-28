"""Patch DexSuite robomimic rollouts for policy-compatible observations."""  # 模块文档字符串：为 DexSuite robomimic rollout 打补丁，使其观测与策略兼容

from __future__ import annotations  # 启用延迟注解求值

from collections.abc import Iterable  # 导入可迭代对象抽象基类
from copy import deepcopy  # 导入深拷贝
from typing import Any  # 导入 Any 类型

_VISUAL_KEY_MARKERS = ("_rgb", "_depth", "_image", "camera", "cameras")  # 用于识别视觉观测键的标记元组
_QUAT_EPS = 1e-6  # 四元数归一化的极小阈值（避免除零）


def obs_keys_from_config(config: Any) -> tuple[str, ...]:  # 定义从配置提取策略观测键的函数
    """Return policy observation keys declared in a robomimic config."""  # 文档字符串：返回 robomimic 配置中声明的策略观测键
    obs_modalities = config.observation.modalities.obs  # 取配置中的观测模态段
    keys: list[str] = []  # 初始化键列表
    for modality in ("low_dim", "rgb", "depth", "scan"):  # 遍历四类观测模态
        keys.extend(getattr(obs_modalities, modality, []) or [])  # 收集该类模态下的键（缺省空列表）
    return tuple(dict.fromkeys(str(key) for key in keys))  # 去重后转为元组返回（保持顺序）


def obs_keys_need_visual_obs(obs_keys: Iterable[str] | None) -> bool:  # 定义判断观测键是否需视觉观测的函数
    """Return whether policy observations require rendered camera tensors."""  # 文档字符串：返回策略观测是否需要渲染的相机张量
    return any(  # 若任一键命中任一视觉标记则返回 True
        any(marker in str(key).lower() for marker in _VISUAL_KEY_MARKERS)  # 判断该键（小写）是否含视觉标记
        for key in obs_keys or ()  # 遍历观测键（空则遍历空元组）
    )  # 结束 any


def ensure_dexsuite_rollout_patches(  # 定义确保 DexSuite rollout 补丁已应用的函数
    obs_keys: Iterable[str] | None = None,  # 策略观测键（可选）
) -> None:  # 无返回值
    """Patch DexSuite robomimic envs for action safety and obs-key filtering."""  # 文档字符串：为 DexSuite robomimic 环境打补丁，实现动作安全与观测键过滤
    env_dexsuite = _import_env_dexsuite()  # 导入（并在 robomimic 中注册）EnvDexsuite 模块

    from dexsuite.environments import base_env  # 导入 dexsuite 的基础环境类

    env_path = getattr(env_dexsuite, "__file__", "<unknown>")  # 取 EnvDexsuite 模块文件路径
    print(f"[robomimic] using EnvDexsuite from: {env_path}")  # 打印所用 EnvDexsuite 的路径

    env_class = env_dexsuite.EnvDexsuite  # 取 EnvDexsuite 类
    env_class._dexsuite_policy_obs_keys = (  # 把策略观测键冻结为类属性（无键则 None）
        frozenset(str(key) for key in obs_keys) if obs_keys else None  # 有键则转为字符串冻结集合
    )  # 结束赋值
    env_class._dexsuite_policy_needs_visual_obs = obs_keys_need_visual_obs(obs_keys)  # 记录策略是否需要视觉观测

    if getattr(env_class, "_dexsuite_rollout_patched", False):  # 若已打过补丁
        return  # 直接返回

    _install_base_env_patch(base_env.BaseEnv)  # 给 dexsuite 基础环境打观测生成补丁
    _install_envdexsuite_patch(env_class)  # 给 EnvDexsuite 类打动作/观测/渲染补丁
    env_class._dexsuite_rollout_patched = True  # 标记已打补丁
    print("[robomimic] patched EnvDexsuite rollout action, observation, and video handling")  # 打印补丁完成信息


def _import_env_dexsuite():  # 定义导入 EnvDexsuite 模块的函数
    """Return the EnvDexsuite module, registering the local copy with robomimic."""  # 文档字符串：返回 EnvDexsuite 模块，并把本地副本注册进 robomimic
    import sys  # 导入 sys（用于注册模块别名）

    try:  # 尝试从 robomimic 官方路径导入
        from robomimic.envs import env_dexsuite  # 导入 robomimic 的 env_dexsuite
    except ImportError:  # 若 robomimic 无此模块
        from . import env_dexsuite  # 从本包导入本地副本

        sys.modules["robomimic.envs.env_dexsuite"] = env_dexsuite  # 把本地副本注册到 robomimic 命名空间
    _install_env_registry_patch(env_dexsuite)  # 安装环境注册补丁
    return env_dexsuite  # 返回模块


def _install_env_registry_patch(env_dexsuite_module) -> None:  # 定义安装环境注册补丁的函数
    """Teach robomimic's env resolution about EnvType.DEXSUITE_TYPE (4)."""  # 文档字符串：让 robomimic 的环境解析认识 EnvType.DEXSUITE_TYPE（值为 4）
    import robomimic.envs.env_base as EB  # 导入 robomimic 环境基类模块
    import robomimic.utils.env_utils as EnvUtils  # 导入 robomimic 环境工具模块

    if not hasattr(EB.EnvType, "DEXSUITE_TYPE"):  # 若 EnvType 还没有 DEXSUITE_TYPE
        EB.EnvType.DEXSUITE_TYPE = 4  # 为其添加值为 4 的枚举项
    if getattr(EnvUtils.get_env_class, "_dexsuite_registered", False):  # 若已注册过
        return  # 直接返回

    original_get_env_class = EnvUtils.get_env_class  # 保存原始 get_env_class 函数

    def get_env_class(env_meta=None, env_type=None, env=None):  # 定义包装后的 get_env_class
        resolved = EnvUtils.get_env_type(env_meta=env_meta, env_type=env_type, env=env)  # 解析实际环境类型
        if resolved == EB.EnvType.DEXSUITE_TYPE:  # 若是 DexSuite 类型
            return env_dexsuite_module.EnvDexsuite  # 返回本地 EnvDexsuite 类
        return original_get_env_class(env_type=resolved)  # 否则交给原始函数解析

    get_env_class._dexsuite_registered = True  # 给包装函数打已注册标记
    EnvUtils.get_env_class = get_env_class  # 用包装函数替换原函数


def _install_base_env_patch(base_env_class) -> None:  # 定义给基础环境打补丁的函数
    base_env_class._dexsuite_original_make_obs = base_env_class._make_obs  # 保存原始 _make_obs 方法
    base_env_class._make_obs = _make_obs_without_unneeded_camera_obs  # 替换为跳过不必要相机观测的版本


def _install_envdexsuite_patch(env_class) -> None:  # 定义给 EnvDexsuite 类打补丁的函数
    env_class._dexsuite_original_init = env_class.__init__  # 保存原始 __init__
    env_class._dexsuite_original_reset = env_class.reset  # 保存原始 reset
    env_class._dexsuite_original_step = env_class.step  # 保存原始 step
    env_class._dexsuite_original_get_observation = env_class.get_observation  # 保存原始 get_observation
    env_class._dexsuite_original_render = env_class.render  # 保存原始 render
    env_class.__init__ = _envdexsuite_init  # 替换 __init__
    env_class._find_genesis_abs_quat_slices = _find_genesis_abs_quat_slices  # 新增查找绝对四元数切片的辅助方法
    env_class._sanitize_action = _sanitize_action  # 新增动作清洗方法
    env_class._filter_policy_obs = _filter_policy_obs  # 新增观测过滤方法
    env_class._render_cached_or_live_camera = _render_cached_or_live_camera  # 新增相机渲染（缓存或实时）方法
    env_class.reset = _envdexsuite_reset  # 替换 reset
    env_class.step = _envdexsuite_step  # 替换 step
    env_class.get_observation = _envdexsuite_get_observation  # 替换 get_observation
    env_class.render = _envdexsuite_render  # 替换 render


def _envdexsuite_init(  # 定义替换后的 EnvDexsuite.__init__
    self,  # 实例自身
    env_name,  # 环境名
    render=False,  # 是否渲染
    render_offscreen=False,  # 是否离屏渲染
    use_image_obs=False,  # 是否用图像观测
    use_depth_obs=False,  # 是否用深度观测
    **env_config,  # 其余环境配置
):  # 初始化方法
    needs_visual_obs = bool(  # 计算是否需要视觉观测
        getattr(self.__class__, "_dexsuite_policy_needs_visual_obs", False),  # 读取类上已设置的需求标志
    )  # 结束计算
    init_config = _envdexsuite_init_config(  # 根据视觉需求决定是否关闭相机
        env_config,  # 原始环境配置
        render=render,  # 传入渲染标志
        render_offscreen=render_offscreen,  # 传入离屏渲染标志
        use_image_obs=use_image_obs,  # 传入图像观测标志
        use_depth_obs=use_depth_obs,  # 传入深度观测标志
        needs_visual_obs=needs_visual_obs,  # 传入视觉需求标志
    )  # 结束调用
    self._dexsuite_original_init(  # 调用原始 __init__
        env_name,  # 环境名
        render=render,  # 渲染标志
        render_offscreen=render_offscreen,  # 离屏渲染标志
        use_image_obs=use_image_obs,  # 图像观测标志
        use_depth_obs=use_depth_obs,  # 深度观测标志
        **init_config,  # 展开处理后的配置
    )  # 结束调用
    self._dexsuite_policy_needs_visual_obs = needs_visual_obs  # 记录视觉需求到实例
    self._env._dexsuite_skip_camera_obs = not needs_visual_obs  # 底层环境标记是否跳过相机观测（不需要视觉时跳过）


def _envdexsuite_init_config(  # 定义构造初始化配置的函数
    env_config: dict[str, Any],  # 原始环境配置
    *,  # 以下参数仅限关键字传参
    render: bool,  # 渲染标志
    render_offscreen: bool,  # 离屏渲染标志
    use_image_obs: bool,  # 图像观测标志
    use_depth_obs: bool,  # 深度观测标志
    needs_visual_obs: bool,  # 视觉需求标志
) -> dict[str, Any]:  # 返回环境配置字典
    needs_any_camera = (  # 判断是否任一情形需要相机
        render or render_offscreen or use_image_obs or use_depth_obs or needs_visual_obs  # 任一为真即需要相机
    )  # 结束判断
    return env_config if needs_any_camera else _disable_env_cameras(env_config)  # 需要相机则原样返回，否则关闭相机


def _make_obs_without_unneeded_camera_obs(self):  # 定义跳过不必要相机观测的 _make_obs
    if not getattr(self, "_dexsuite_skip_camera_obs", False):  # 若无需跳过相机观测
        return self._dexsuite_original_make_obs()  # 调用原始 _make_obs
    return {"state": _state_obs_with_action_terms(self), "cameras": {}}  # 否则返回仅状态（含动作项）与空相机的观测


def _state_obs_with_action_terms(env) -> dict[str, Any]:  # 定义构造含动作项的状态观测的函数
    import torch  # 导入 torch

    state = env.robot.get_obs()  # 取机器人观测（状态）
    extras = env._get_extra_obs() or {}  # 取额外观测（缺省空字典）
    for key, value in extras.items():  # 遍历额外观测键值对
        tensor = (  # 把值转成张量
            value if torch.is_tensor(value) else torch.as_tensor(value, device=env.device)  # 已是张量则直接用，否则转张量
        )  # 结束判断
        state.setdefault("other", {})[key] = tensor  # 写入状态 other 子字典
    state.setdefault("other", {})["action"] = env._current_action.clone()  # 写入当前动作
    state.setdefault("other", {})["last_action"] = env._last_action.clone()  # 写入上一动作
    return state  # 返回状态字典


def _envdexsuite_reset(self):  # 定义替换后的 reset
    return self._filter_policy_obs(self._dexsuite_original_reset())  # 调用原始 reset 并过滤策略观测


def _envdexsuite_step(self, action):  # 定义替换后的 step
    obs, reward, done, info = self._dexsuite_original_step(self._sanitize_action(action))  # 先清洗动作再调用原始 step
    return self._filter_policy_obs(obs), reward, done, info  # 过滤观测后返回四元组


def _envdexsuite_get_observation(self, obs=None):  # 定义替换后的 get_observation
    return self._filter_policy_obs(self._dexsuite_original_get_observation(obs))  # 调用原始取观测并过滤


def _envdexsuite_render(self, mode="human", height=None, width=None, camera_name=None):  # 定义替换后的 render
    if mode == "rgb_array":  # 若为数组渲染模式
        return self._render_cached_or_live_camera(camera_name, height, width)  # 走缓存或实时相机渲染
    return self._dexsuite_original_render(  # 否则调用原始渲染
        mode=mode,  # 传入模式
        height=height,  # 传入高度
        width=width,  # 传入宽度
        camera_name=camera_name,  # 传入相机名
    )  # 结束调用


def _find_genesis_abs_quat_slices(self):  # 定义查找 genesis 绝对四元数控制分段的函数
    layout = getattr(getattr(self._env, "robot", None), "_layout", None)  # 取机器人布局（可能为 None）
    if layout is None:  # 若无布局
        return []  # 返回空列表

    slices = []  # 初始化切片列表
    for seg in getattr(layout, "segments", ()):  # 遍历布局中的动作分段
        ctrl = getattr(seg, "ctrl", None)  # 取该分段的控制器
        if _is_genesis_abs_quat_segment(ctrl, seg):  # 若是 genesis 绝对四元数分段
            slices.append((int(seg.start), int(seg.stop)))  # 记录该分段在动作向量中的起止位置
    return slices  # 返回切片列表


def _is_genesis_abs_quat_segment(ctrl, seg) -> bool:  # 定义判断是否为 genesis 绝对四元数分段的函数
    return (  # 返回以下条件是否同时成立
        ctrl is not None  # 控制器非空
        and ctrl.__class__.__name__ == "OSCPoseAbsoluteQuatController"  # 类名为绝对四元数位姿控制器
        and getattr(ctrl, "backend", None) == "genesis_internal"  # 后端为 genesis_internal
        and int(seg.stop) - int(seg.start) >= 7  # 分段长度至少 7（3 位置 + 4 四元数）
    )  # 结束返回


def _sanitize_action(self, action):  # 定义动作清洗函数（限幅、去 NaN、四元数归一化）
    import numpy as np  # 导入 numpy
    import torch  # 导入 torch

    act_t = _action_to_tensor(self, action, np=np, torch=torch)  # 把动作转为指定设备上的 float32 张量副本
    if act_t.shape[-1] != self._action_dim:  # 若动作最后一维与动作维度不符
        raise ValueError(  # 抛值错误
            f"Expected action dim {self._action_dim}, got shape {tuple(act_t.shape)}",  # 提示期望与实际形状
        )  # 结束异常

    _ensure_action_bounds(self, torch=torch)  # 确保已缓存动作上下界
    _ensure_abs_quat_slices(self)  # 确保已计算绝对四元数切片
    act_t = torch.nan_to_num(act_t, nan=0.0, posinf=0.0, neginf=0.0)  # 把 NaN/无穷替换为 0
    act_t = torch.minimum(torch.maximum(act_t, self._action_low), self._action_high)  # 把动作裁剪到动作空间上下界内
    _normalize_abs_quat_actions(act_t, self._genesis_abs_quat_slices, torch=torch)  # 归一化绝对四元数分段
    return act_t  # 返回清洗后的动作


def _action_to_tensor(env, action, *, np, torch):  # 定义动作转张量的函数
    if isinstance(action, np.ndarray):  # 若动作是 numpy 数组
        return torch.from_numpy(action).to(env._device, dtype=torch.float32).clone()  # 转张量、移到设备、转 float32 并克隆
    if torch.is_tensor(action):  # 若动作已是张量
        return action.to(env._device, dtype=torch.float32).clone()  # 移到设备、转 float32 并克隆
    raise TypeError(f"action must be np.ndarray or torch.Tensor, got {type(action)}")  # 其他类型抛类型错误


def _ensure_action_bounds(env, *, torch) -> None:  # 定义确保缓存动作上下界的函数
    if hasattr(env, "_action_low"):  # 若已有下界
        return  # 直接返回
    env._action_low = torch.as_tensor(  # 缓存动作空间下界
        env._env.action_space.low,  # 取底层环境动作空间下界
        device=env._device,  # 指定设备
        dtype=torch.float32,  # 指定 dtype
    )  # 结束赋值
    env._action_high = torch.as_tensor(  # 缓存动作空间上界
        env._env.action_space.high,  # 取底层环境动作空间上界
        device=env._device,  # 指定设备
        dtype=torch.float32,  # 指定 dtype
    )  # 结束赋值


def _ensure_abs_quat_slices(env) -> None:  # 定义确保已计算绝对四元数切片的函数
    if not hasattr(env, "_genesis_abs_quat_slices"):  # 若尚未计算
        env._genesis_abs_quat_slices = env._find_genesis_abs_quat_slices()  # 计算并缓存


def _normalize_abs_quat_actions(action, slices, *, torch) -> None:  # 定义归一化绝对四元数动作分段的函数
    action_2d = action.unsqueeze(0) if action.ndim == 1 else action  # 一维动作扩成二维便于统一处理
    for start, _stop in slices:  # 遍历每个四元数分段
        quat = action_2d[..., start + 3 : start + 7]  # 取分段中的四元数部分（跳过前 3 个位置分量）
        quat_norm = quat.norm(dim=-1, keepdim=True)  # 计算四元数模长
        quat_identity = torch.zeros_like(quat)  # 构造单位四元数占位（全 0）
        quat_identity[..., 0] = 1.0  # 首分量设为 1（单位四元数 [1,0,0,0]）
        quat.copy_(  # 原地写回归一化后的四元数
            torch.where(  # 按条件选择
                quat_norm > _QUAT_EPS,  # 模长大于阈值则用归一化值
                quat / quat_norm.clamp_min(_QUAT_EPS),  # 四元数除以（截断下限的）模长
                quat_identity,  # 否则用单位四元数兜底
            ),  # 结束 where
        )  # 结束 copy_


def _filter_policy_obs(self, obs):  # 定义按策略观测键过滤观测的函数
    keys = getattr(self.__class__, "_dexsuite_policy_obs_keys", None)  # 取策略观测键集合
    if not keys or not isinstance(obs, dict):  # 若无键或观测不是字典
        return obs  # 原样返回
    return {key: value for key, value in obs.items() if key in keys}  # 只保留策略需要的键


def _render_cached_or_live_camera(self, camera_name, height, width):  # 定义相机帧渲染（缓存优先）函数
    frame = _cached_camera_frame(self, camera_name)  # 先尝试从缓存观测取帧
    if frame is None:  # 若缓存无帧
        frame = _render_live_camera_frame(self, camera_name)  # 实时渲染一帧
    return _format_video_frame(frame, height=height, width=width)  # 格式化帧并返回


def _disable_env_cameras(env_config: dict[str, Any]) -> dict[str, Any]:  # 定义关闭环境相机的函数
    config = deepcopy(env_config)  # 深拷贝配置避免修改原对象
    options = config.get("options", config)  # 取 options 段（无则用配置本身）
    options["cameras"] = {"static": {}, "dynamic": {}, "modalities": ["rgb"]}  # 置为空的静态/动态相机
    return config  # 返回修改后的配置


def _cached_camera_frame(env, camera_name: str | None):  # 定义从缓存观测取相机帧的函数
    obs = getattr(env, "_last_obs_np", None)  # 取最近一次 numpy 观测
    if not isinstance(obs, dict):  # 若非字典
        return None  # 返回 None

    names = [camera_name, "front"]  # 候选相机名（请求名优先，其次 front）
    for name in names:  # 遍历候选名
        if name:  # 若名字非空
            frame = obs.get(f"cameras_{name}_rgb")  # 按 flattened 键取 RGB 帧
            if frame is not None:  # 若存在
                return frame  # 返回该帧

    for key, frame in obs.items():  # 遍历所有观测键
        if str(key).startswith("cameras_") and str(key).endswith("_rgb"):  # 命中任一相机 RGB 键
            return frame  # 返回该帧
    return None  # 找不到则返回 None


def _render_live_camera_frame(env, camera_name: str | None):  # 定义实时渲染相机帧的函数
    camera_sys = getattr(getattr(env, "_env", None), "camera_sys", None)  # 取底层环境的相机系统
    cameras = getattr(camera_sys, "_cams", {})  # 取相机字典
    if not cameras:  # 若无相机
        return None  # 返回 None

    selected = camera_name if camera_name in cameras else None  # 请求名存在则选用，否则 None
    if selected is None and "front" in cameras:  # 若未选定且存在 front 相机
        selected = "front"  # 选用 front
    if selected is None:  # 仍无则
        selected = next(iter(cameras))  # 取第一个可用相机

    camera, _spec = cameras[selected]  # 取相机对象与规格
    frames = camera.render(depth=False, segmentation=False, normal=False)  # 仅渲染 RGB 帧
    return frames[0] if frames else None  # 返回第一帧（无则 None）


def _format_video_frame(frame, *, height: int | None, width: int | None):  # 定义格式化视频帧的函数
    import numpy as np  # 导入 numpy

    out_height = int(height or 512)  # 输出高度（缺省 512）
    out_width = int(width or 512)  # 输出宽度（缺省 512）
    if frame is None:  # 若无帧
        return np.zeros((out_height, out_width, 3), dtype=np.uint8)  # 返回全黑帧

    arr = _frame_to_hwc_array(frame)  # 把帧转为 HWC 数组
    if arr is None:  # 若转换失败
        return np.zeros((out_height, out_width, 3), dtype=np.uint8)  # 返回全黑帧

    arr = _frame_to_uint8(arr)  # 转为 uint8
    if (arr.shape[0], arr.shape[1]) != (out_height, out_width):  # 若尺寸不符
        arr = _resize_frame_nearest(arr, out_height, out_width)  # 最近邻缩放
    return arr  # 返回帧


def _frame_to_hwc_array(frame):  # 定义帧转 HWC 数组的函数
    import numpy as np  # 导入 numpy
    import torch  # 导入 torch

    if torch.is_tensor(frame):  # 若帧是张量
        frame = frame.detach().cpu().numpy()  # detach 并转 numpy
    arr = np.asarray(frame)  # 转成 numpy 数组
    if arr.ndim == 4 and arr.shape[0] == 1:  # 若含 batch 维（NCHW 或 NHWC）
        arr = arr[0]  # 去掉 batch 维
    if arr.ndim == 2:  # 若为灰度 HxW
        arr = arr[..., None]  # 加通道维
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):  # 若为 CHW
        arr = np.transpose(arr, (1, 2, 0))  # 转置为 HWC
    if arr.ndim == 3 and arr.shape[-1] == 1:  # 若单通道 HxWx1
        arr = np.repeat(arr, 3, axis=-1)  # 复制为 3 通道
    if arr.ndim != 3:  # 最终若不是 3 维
        return None  # 返回 None
    return arr[..., :3]  # 只取前 3 通道并返回


def _frame_to_uint8(arr):  # 定义数组转 uint8 的函数
    import numpy as np  # 导入 numpy

    if arr.dtype != np.uint8:  # 若已是 uint8 则跳过
        if arr.size and arr.max() <= 1.0 and arr.min() >= 0.0:  # 若数值在 [0,1]
            return (arr * 255.0).astype(np.uint8)  # 乘 255 转 uint8
        return np.clip(arr, 0, 255).astype(np.uint8)  # 否则裁剪到 [0,255] 再转 uint8
    return arr  # 已是 uint8 则原样返回


def _resize_frame_nearest(arr, height: int, width: int):  # 定义最近邻缩放帧的函数
    import numpy as np  # 导入 numpy

    yy = np.linspace(0, arr.shape[0] - 1, height).astype(np.int64)  # 生成目标高度对应的行索引
    xx = np.linspace(0, arr.shape[1] - 1, width).astype(np.int64)  # 生成目标宽度对应的列索引
    return arr[yy][:, xx]  # 按索引采样实现最近邻缩放并返回
