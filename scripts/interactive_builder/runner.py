"""Environment runner for builder specs (torch-only actions).

This module intentionally keeps teleoperation support minimal and strict:
- The environment is always stepped with a torch.Tensor action.
- Device adapters return a flat action vector matching env.action_space.

Device support:
- keyboard: Uses dexsuite.devices.Keyboard when available (pynput-based).
- spacemouse: Uses dexsuite.devices.Spacemouse (requires evdev on Linux, or hidapi
  on macOS/Windows).
- vive_controller / vive_tracker: Uses Vive devices (requires openvr).
- none: Sends zero actions.

Notes:
    This runner focuses on single-arm teleop. For bimanual robots you can still
    run the environment with --input none (or extend this module to drive each
    arm independently).
"""

from __future__ import annotations  # 启用延迟求值的注解

import contextlib  # 上下文工具，用于静默忽略异常
import time  # 时间工具，用于循环节拍控制
from dataclasses import dataclass  # 数据类装饰器
from typing import Any, Protocol  # 任意类型与协议类型

import torch  # PyTorch 张量计算

if __package__:  # 以包形式导入
    from scripts.interactive_builder.spec import BuilderSpec  # 包内路径导入构建器规格
else:  # 作为独立脚本运行
    from spec import BuilderSpec  # 同目录导入构建器规格


class ActionSource(Protocol):  # 动作来源协议：为 env.step(action) 生产 torch 动作
    """Produce torch actions for env.step(action)."""

    def next_action(self) -> torch.Tensor:  # 返回下一帧动作张量
        """Return the next flat action tensor."""
        ...  # 协议占位，具体由实现类提供

    def close(self) -> None:  # 释放设备资源
        """Release any device resources held by the action source."""
        ...  # 协议占位


def run_from_spec(spec: BuilderSpec, *, input_device: str | None = None) -> int:  # 根据规格构建环境并运行遥操作循环
    """Build an environment from spec and run a teleop loop.

    Args:
        spec: Builder spec.
        input_device: Teleoperation device name.

    Returns:
        Exit code (0 success).
    """
    import dexsuite as ds  # 延迟导入 dexsuite 主包（会触发仿真初始化）

    input_device = spec.input_device if input_device is None else str(input_device)  # 未指定时使用规格中的输入设备

    if spec.type_of_robot == "bimanual" and input_device != "none":  # 双臂模式目前仅支持无输入
        raise ValueError(  # 抛出错误
            "Teleop input is currently implemented for single-arm robots only. "  # 说明仅支持单臂遥操作
            "Use --input none for bimanual (or extend runner.py).",  # 提示双臂改用 none 或扩展代码
        )

    kw = spec.to_make_kwargs()  # 将规格转换为 dexsuite.make 的关键字参数
    env = ds.make(spec.task, **kw)  # 创建环境实例
    try:  # 确保环境最终被关闭
        env.reset()  # 重置环境到初始状态
        src = _make_action_source(env, input_device=str(input_device))  # 根据输入设备创建动作来源
        try:  # 确保动作来源最终被关闭
            _loop(env, spec, src)  # 进入遥操作主循环
        finally:  # 无论是否异常
            src.close()  # 释放设备
    finally:  # 无论是否异常
        env.close()  # 关闭环境
    return 0  # 成功退出码


def _loop(env, spec: BuilderSpec, src: ActionSource) -> None:  # 遥操作主循环
    dt = 1.0 / float(max(1, spec.control_hz))  # 每步目标时长（秒），防止除零
    n_envs = int(getattr(env, "n_envs", 1) or 1)  # 读取并行环境数，缺失按 1

    last = time.time()  # 记录上一帧时间戳
    try:  # 捕获 Ctrl+C 以优雅退出
        while True:  # 无限循环，直至中断
            a = src.next_action()  # 获取下一帧动作
            if not torch.is_tensor(a):  # 动作必须是 torch 张量
                raise TypeError("ActionSource must return a torch.Tensor.")  # 否则报错
            if a.dtype != torch.float32:  # 若类型不是 float32
                a = a.to(dtype=torch.float32)  # 转为 float32

            if n_envs > 1 and a.ndim == 1:  # 多环境且动作为一维
                a = a.unsqueeze(0).repeat(n_envs, 1)  # 广播到每个环境

            with torch.no_grad():  # 推理时不需要梯度
                _obs, _reward, terminated, truncated, info = env.step(a)  # 推进一步

            # Best-effort done handling across scalar/tensor returns. DexSuite  # 尽力兼容标量/张量的结束标志
            # BaseEnv already auto-resets and reports that via info["needs_reset"];  # BaseEnv 会自动重置并汇报
            # only reset here for Gym-style envs that do not do it internally.  # 仅为不自重置的环境手动重置
            done = _as_bool_any(terminated) or _as_bool_any(truncated)  # 判断是否回合结束
            if done and "needs_reset" not in info:  # 结束且环境未自动重置
                env.reset()  # 手动重置

            # Frame pacing (best-effort)  # 帧节拍控制（尽力而为）
            now = time.time()  # 当前时间戳
            sleep = dt - (now - last)  # 计算需要休眠的剩余时间
            if sleep > 0:  # 若仍需等待
                time.sleep(sleep)  # 休眠以匹配控制频率
            last = now  # 更新上一帧时间
    except KeyboardInterrupt:  # 用户按 Ctrl+C
        return  # 正常退出循环


def _as_bool_any(x: Any) -> bool:  # 将标量或张量结束标志转为布尔
    if torch.is_tensor(x):  # 若为张量
        if x.numel() == 1:  # 单元素张量
            return bool(x.item())  # 取标量值转布尔
        return bool(torch.any(x).item())  # 多元素时任一为真即为真
    return bool(x)  # 非张量直接转布尔


def _robot_device(env) -> torch.device:  # 推断机器人所在计算设备
    dev = getattr(getattr(env, "robot", None), "device", None)  # 尝试读取 robot.device
    if isinstance(dev, torch.device):  # 若已是 torch.device
        return dev  # 直接返回
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 否则按 CUDA 可用性选择


@dataclass(frozen=True)  # 不可变数据类
class _LayoutInfo:  # 动作布局信息
    arm_dim: int  # 机械臂动作维度
    grip_dim: int  # 夹爪动作维度


def _tensor1d_or_none(x: Any, *, device: torch.device) -> torch.Tensor | None:  # 将值转为设备上的一维张量或 None
    if x is None:  # 输入为空
        return None  # 返回 None
    t = torch.as_tensor(x, dtype=torch.float32, device=device).reshape(-1)  # 转为 float32 一维张量
    return t.contiguous()  # 返回连续内存张量


def _expand_scalar_gripper_action(  # 将一维开合标量展开到多关节夹爪动作空间
    env,  # 环境实例
    *,  # 仅关键字参数
    scalar: torch.Tensor,  # 开合标量（-1 打开，+1 闭合）
    grip_dim: int,  # 夹爪动作维度
    device: torch.device,  # 计算设备
) -> torch.Tensor:  # 返回夹爪动作张量
    """Expand a 1D open/close command into the gripper controller action space.

    Builder devices expose a single gripper scalar, but several DexSuite
    grippers use multiple joints. Repeating the same scalar across all joints is
    wrong for mirrored hands like Franka tactile, where the open pose is
    `[+d, -d]`. Instead, interpolate from the model's open target at -1 to its
    closed target at +1, then map that physical target back into the
    controller's action space.
    """
    s = scalar.to(device=device, dtype=torch.float32).reshape(())  # 转为设备上的标量张量
    robot = getattr(env, "robot", None)  # 取机器人对象
    hand_ctrl = getattr(robot, "hand_ctrl", None)  # 取手部控制器
    gripper_model = getattr(robot, "gripper", None)  # 取夹爪模型

    open_q = _tensor1d_or_none(getattr(gripper_model, "open_q", None), device=device)  # 读取张开目标关节角
    if open_q is None:  # 若模型没有 open_q
        open_q = _tensor1d_or_none(  # 尝试回退到 home_q
            getattr(gripper_model, "home_q", None), device=device  # 读取 home_q
        )
    if open_q is None or open_q.numel() != grip_dim:  # 无法取得或维度不匹配
        return s.view(1).repeat(grip_dim)  # 退化为重复标量

    close_q = _tensor1d_or_none(  # 读取闭合目标关节角
        getattr(gripper_model, "closed_q", None),  # 读取 closed_q
        device=device,  # 设备
    )
    if close_q is None:  # 没有闭合目标
        close_q = torch.zeros_like(open_q)  # 用全零近似
    if close_q.numel() != grip_dim:  # 维度不匹配
        return s.view(1).repeat(grip_dim)  # 退化为重复标量

    alpha = ((s.clamp(-1.0, 1.0) + 1.0) * 0.5).to(dtype=torch.float32)  # 将 -1..1 映射到 0..1 的插值系数
    q_target = torch.lerp(open_q, close_q, alpha).contiguous()  # 在张开与闭合之间线性插值

    normalized = bool(getattr(hand_ctrl, "normalized", False))  # 判断控制器是否使用归一化动作空间
    if not normalized:  # 非归一化直接返回物理目标
        return q_target  # 返回关节目标

    lo = _tensor1d_or_none(getattr(hand_ctrl, "_lo_1d", None), device=device)  # 读取控制器下界
    hi = _tensor1d_or_none(getattr(hand_ctrl, "_hi_1d", None), device=device)  # 读取控制器上界
    if lo is None or hi is None or lo.numel() != grip_dim or hi.numel() != grip_dim:  # 控制器界不可用
        lo = _tensor1d_or_none(getattr(gripper_model, "q_lo", None), device=device)  # 回退到模型关节下界
        hi = _tensor1d_or_none(getattr(gripper_model, "q_hi", None), device=device)  # 回退到模型关节上界
    if lo is None or hi is None or lo.numel() != grip_dim or hi.numel() != grip_dim:  # 仍不可用
        return s.view(1).repeat(grip_dim)  # 退化为重复标量

    denom = hi - lo  # 归一化分母（区间宽度）
    safe_denom = torch.where(denom.abs() > 1e-8, denom, torch.ones_like(denom))  # 避免除零
    return (2.0 * (q_target - lo) / safe_denom - 1.0).clamp(-1.0, 1.0).contiguous()  # 映射到 [-1,1] 动作空间


def _normalize_gripper_action(  # 将设备原始夹爪动作规范到控制器动作形状
    env,  # 环境实例
    *,  # 仅关键字参数
    gripper: torch.Tensor,  # 原始夹爪动作
    grip_dim: int,  # 目标夹爪维度
    device: torch.device,  # 计算设备
) -> torch.Tensor:  # 返回规范化后的夹爪动作
    """Normalize a raw device gripper action to the controller action shape."""
    grip = gripper.to(device=device, dtype=torch.float32).flatten()  # 转为设备上的 float32 一维张量
    if grip.numel() == 1 and grip_dim > 1:  # 单标量但夹爪多关节
        grip = _expand_scalar_gripper_action(  # 展开为多关节动作
            env,  # 环境
            scalar=grip[0],  # 取标量
            grip_dim=grip_dim,  # 目标维度
            device=device,  # 设备
        )
    if grip.numel() != grip_dim:  # 维度仍不匹配
        raise ValueError(  # 抛出错误
            f"gripper action dim mismatch: expected {grip_dim}, got {grip.numel()}",  # 错误信息
        )
    return grip.contiguous()  # 返回连续内存张量


def _current_gripper_action(  # 读取夹爪当前物理关节状态并映射回动作空间
    env,  # 环境实例
    *,  # 仅关键字参数
    grip_dim: int,  # 夹爪动作维度
    device: torch.device,  # 计算设备
) -> torch.Tensor:  # 返回当前夹爪动作
    """Map the gripper's current physical joint state back into action space."""
    robot = getattr(env, "robot", None)  # 取机器人对象
    hand_ctrl = getattr(robot, "hand_ctrl", None)  # 取手部控制器
    hand_ent = getattr(robot, "hand_ent", None)  # 取手部实体
    if hand_ctrl is None or hand_ent is None:  # 缺少控制器或实体
        return torch.zeros(grip_dim, dtype=torch.float32, device=device)  # 返回零动作

    qpos = hand_ent.get_dofs_position()  # 读取手部关节位置
    qpos = torch.as_tensor(qpos, dtype=torch.float32, device=device)  # 转为设备上的张量
    qpos_1d = qpos[0] if qpos.ndim == 2 else qpos  # 若为二维则取第一个环境
    qpos_1d = qpos_1d.reshape(-1)  # 展平为一维

    dofs_idx = getattr(hand_ctrl, "dofs_idx", None)  # 读取控制器使用的关节索引
    ctrl_q = qpos_1d[dofs_idx] if dofs_idx is not None else qpos_1d[:grip_dim]  # 取受控关节位置

    if ctrl_q.numel() != grip_dim:  # 维度不匹配
        return torch.zeros(grip_dim, dtype=torch.float32, device=device)  # 返回零动作

    normalized = bool(getattr(hand_ctrl, "normalized", False))  # 判断是否归一化动作空间
    if not normalized:  # 非归一化直接返回物理位置
        return ctrl_q.contiguous()  # 返回连续张量

    lo = _tensor1d_or_none(getattr(hand_ctrl, "_lo_1d", None), device=device)  # 读取控制器下界
    hi = _tensor1d_or_none(getattr(hand_ctrl, "_hi_1d", None), device=device)  # 读取控制器上界
    if lo is None or hi is None or lo.numel() != grip_dim or hi.numel() != grip_dim:  # 界不可用
        return torch.zeros(grip_dim, dtype=torch.float32, device=device)  # 返回零动作

    denom = hi - lo  # 区间宽度
    safe_denom = torch.where(denom.abs() > 1e-8, denom, torch.ones_like(denom))  # 避免除零
    return (2.0 * (ctrl_q - lo) / safe_denom - 1.0).clamp(-1.0, 1.0).contiguous()  # 映射到 [-1,1]


def _layout_info(env) -> _LayoutInfo:  # 读取机器人动作布局中机械臂与夹爪的维度
    robot = getattr(env, "robot", None)  # 取机器人对象
    layout = getattr(robot, "_layout", None)  # 取动作布局对象
    if layout is None or not getattr(layout, "segments", None):  # 布局缺失
        raise RuntimeError("Robot action layout not available (robot._layout missing).")  # 抛出错误

    def _w(seg) -> int:  # 计算单个动作段的宽度
        return int(seg.stop - seg.start)  # 用结束减起始得到维度

    segs = list(layout.segments)  # 取所有动作段
    # Single-arm convention: [manipulator, gripper?]  # 单臂约定：先机械臂后夹爪
    arm_dim = _w(segs[0]) if segs else 0  # 第一段为机械臂维度
    grip_dim = _w(segs[1]) if len(segs) > 1 else 0  # 第二段为夹爪维度（若存在）
    return _LayoutInfo(arm_dim=arm_dim, grip_dim=grip_dim)  # 返回布局信息


def _pack_single_action(  # 将位姿与夹爪动作打包为单臂完整动作张量
    env,  # 环境实例
    *,  # 仅关键字参数
    pose: torch.Tensor | None,  # 机械臂位姿动作
    gripper: torch.Tensor | None,  # 夹爪动作
) -> torch.Tensor:  # 返回打包后的动作
    info = _layout_info(env)  # 读取布局维度
    dev = _robot_device(env)  # 确定计算设备
    if pose is None:  # 位姿缺失
        pose = torch.zeros(info.arm_dim, dtype=torch.float32, device=dev)  # 用零动作填充
    pose = pose.to(device=dev, dtype=torch.float32).flatten()  # 转到设备并展平
    if pose.numel() != info.arm_dim:  # 维度不匹配
        raise ValueError(  # 抛出错误
            f"arm action dim mismatch: expected {info.arm_dim}, got {pose.numel()}",  # 错误信息
        )

    if info.grip_dim == 0:  # 无夹爪维度
        return pose.contiguous()  # 仅返回位姿

    if gripper is None:  # 夹爪动作缺失
        grip = torch.zeros(info.grip_dim, dtype=torch.float32, device=dev)  # 用零动作填充
    else:  # 有夹爪动作
        grip = _normalize_gripper_action(  # 规范化夹爪动作
            env,  # 环境
            gripper=gripper,  # 原始夹爪动作
            grip_dim=info.grip_dim,  # 目标维度
            device=dev,  # 设备
        )
    return torch.cat([pose, grip], dim=0).contiguous()  # 拼接位姿与夹爪动作


class _ZeroSource:  # 零动作来源，用于 --input none
    def __init__(self, env) -> None:  # 初始化零动作来源
        self._env = env  # 保存环境引用
        self._dev = _robot_device(env)  # 计算设备
        self._dim = int(getattr(env.action_space, "shape", (0,))[0])  # 动作维度

    def next_action(self) -> torch.Tensor:  # 返回全零动作
        return torch.zeros(self._dim, dtype=torch.float32, device=self._dev)  # 构造零张量

    def close(self) -> None:  # 释放资源
        return None  # 无需清理


class _DexsuiteDictDeviceSource:  # 包装 dexsuite.devices 设备，将字典动作打包为张量
    """Wrap a dexsuite.devices device instance and pack its dict actions into a tensor."""

    def __init__(self, env, *, device_obj) -> None:  # 初始化设备动作来源
        self._env = env  # 保存环境引用
        self._dev_obj = device_obj  # 保存底层设备对象
        self._dev = _robot_device(env)  # 计算设备
        info = _layout_info(env)  # 读取动作布局
        self._grip_dim = info.grip_dim  # 记录夹爪维度
        self._grip_hold: torch.Tensor | None = None  # 夹爪保持值缓存

    def _resolve_gripper(self, raw: Any) -> torch.Tensor | None:  # 解析并保持夹爪动作
        if self._grip_dim == 0:  # 无夹爪
            return None  # 返回 None
        if self._grip_hold is None:  # 首次调用时用当前物理状态初始化
            self._grip_hold = _current_gripper_action(  # 读取当前夹爪动作
                self._env,  # 环境
                grip_dim=self._grip_dim,  # 夹爪维度
                device=self._dev,  # 设备
            )
        if raw is None:  # 设备未提供夹爪动作
            return self._grip_hold  # 沿用保持值

        grip = torch.as_tensor(raw, dtype=torch.float32, device=self._dev).flatten()  # 转为设备上的一维张量
        if grip.numel() == 0 or bool(torch.all(grip.abs() <= 1e-6).item()):  # 空或近似全零
            return self._grip_hold  # 视为无效，沿用保持值

        resolved = _normalize_gripper_action(  # 规范化有效夹爪动作
            self._env,  # 环境
            gripper=grip,  # 原始动作
            grip_dim=self._grip_dim,  # 目标维度
            device=self._dev,  # 设备
        )
        self._grip_hold = resolved.clone()  # 缓存新的保持值
        return resolved  # 返回解析结果

    def next_action(self) -> torch.Tensor:  # 读取设备动作并打包
        d = self._dev_obj.get_action()  # 从设备读取字典动作
        pose = d.get("pose")  # 取位姿部分
        grip = self._resolve_gripper(d.get("gripper"))  # 取夹爪部分
        pose_t = None if pose is None else torch.as_tensor(pose, dtype=torch.float32)  # 位姿转张量（可能为空）
        grip_t = None if grip is None else torch.as_tensor(grip, dtype=torch.float32)  # 夹爪转张量（可能为空）
        return _pack_single_action(self._env, pose=pose_t, gripper=grip_t)  # 打包为完整动作

    def close(self) -> None:  # 关闭底层设备
        if hasattr(self._dev_obj, "close"):  # 若设备提供 close 方法
            with contextlib.suppress(Exception):  # 忽略关闭过程中的异常
                self._dev_obj.close()  # 调用关闭


def _require_arm_dim(dims: _LayoutInfo, *, input_device: str, expected: int) -> None:  # 校验机械臂动作维度是否符合设备要求
    if dims.arm_dim != expected:  # 维度不符
        raise ValueError(  # 抛出错误
            f"{input_device} teleop currently supports only {expected}D pose "  # 说明仅支持指定维度
            f"controllers (got arm_dim={dims.arm_dim}).",  # 附上实际维度
        )


def _make_keyboard_source(env, dims: _LayoutInfo) -> ActionSource:  # 创建键盘动作来源
    _require_arm_dim(dims, input_device="keyboard", expected=6)  # 键盘要求 6 维位姿
    try:  # 尝试导入键盘设备
        from dexsuite.devices import Keyboard  # type: ignore  # 导入 Keyboard 设备类
    except Exception as exc:  # pragma: no cover  # 导入失败（覆盖率标记）
        raise RuntimeError(  # 抛出错误
            "Keyboard teleop requires 'pynput' (pip install pynput).",  # 提示安装 pynput
        ) from exc  # 保留异常链

    dev = Keyboard(  # 构造键盘设备
        controller="OSCPose",  # 控制器类型为 OSC 位姿
        normalized=True,  # 使用归一化动作
        gripper=(dims.grip_dim > 0),  # 是否存在夹爪
    )
    return _DexsuiteDictDeviceSource(env, device_obj=dev)  # 包装为动作来源


def _make_spacemouse_source(env, dims: _LayoutInfo) -> ActionSource:  # 创建空间鼠标动作来源
    _require_arm_dim(dims, input_device="spacemouse", expected=6)  # 空间鼠标要求 6 维位姿
    from dexsuite.devices import Spacemouse  # type: ignore  # 先导入设备类（缺失会直接抛错）

    try:  # 尝试实例化设备
        dev = Spacemouse(  # 构造空间鼠标设备
            path_or_ids=None,  # 使用默认设备路径
            controller="OSCPose",  # 控制器类型
            normalized=True,  # 归一化动作
            gripper=(dims.grip_dim > 0),  # 是否存在夹爪
        )
    except Exception as exc:  # pragma: no cover  # 实例化失败（覆盖率标记）
        raise RuntimeError(  # 抛出错误
            "Spacemouse teleop requires dexsuite[spacemouse] and OS access to the device "  # 说明依赖与访问要求
            "(/dev/input on Linux, or HIDAPI on macOS/Windows).",  # 各平台设备访问方式
        ) from exc  # 保留异常链
    return _DexsuiteDictDeviceSource(env, device_obj=dev)  # 包装为动作来源


def _make_vive_controller_source(env, dims: _LayoutInfo) -> ActionSource:  # 创建 Vive 手柄动作来源
    _require_arm_dim(dims, input_device="vive_controller", expected=7)  # Vive 手柄要求 7 维位姿
    try:  # 尝试导入 Vive 手柄设备
        from dexsuite.devices import ViveController  # type: ignore  # 导入 ViveController 类
    except Exception as exc:  # pragma: no cover  # 导入失败（覆盖率标记）
        raise RuntimeError("Vive controller teleop requires 'openvr'.") from exc  # 提示依赖 openvr
    return _DexsuiteDictDeviceSource(env, device_obj=ViveController(side="left"))  # 左手柄包装为动作来源


def _make_vive_tracker_source(env, dims: _LayoutInfo) -> ActionSource:  # 创建 Vive 追踪器动作来源
    _require_arm_dim(dims, input_device="vive_tracker", expected=7)  # Vive 追踪器要求 7 维位姿
    try:  # 尝试导入 Vive 追踪器设备
        from dexsuite.devices import ViveTracker  # type: ignore  # 导入 ViveTracker 类
    except Exception as exc:  # pragma: no cover  # 导入失败（覆盖率标记）
        raise RuntimeError("Vive tracker teleop requires 'openvr'.") from exc  # 提示依赖 openvr
    return _DexsuiteDictDeviceSource(env, device_obj=ViveTracker(side="center"))  # 中间追踪器包装为动作来源


def _make_action_source(env, *, input_device: str) -> ActionSource:  # 根据输入设备名创建动作来源
    input_device = str(input_device).lower()  # 统一转为小写
    if input_device == "none":  # 无输入
        return _ZeroSource(env)  # 返回零动作来源

    dims = _layout_info(env)  # 读取动作布局
    if input_device == "keyboard":  # 键盘
        return _make_keyboard_source(env, dims)  # 创建键盘来源
    if input_device == "spacemouse":  # 空间鼠标
        return _make_spacemouse_source(env, dims)  # 创建空间鼠标来源
    if input_device == "vive_controller":  # Vive 手柄
        return _make_vive_controller_source(env, dims)  # 创建手柄来源
    if input_device == "vive_tracker":  # Vive 追踪器
        return _make_vive_tracker_source(env, dims)  # 创建追踪器来源

    raise ValueError(f"Unknown input_device: {input_device!r}")  # 未知设备名报错


if __name__ == "__main__":  # 作为脚本直接运行
    if __package__:  # 以包形式运行
        from scripts.interactive_builder.cli import main  # 包内导入命令行入口
    else:  # 作为独立脚本运行
        from cli import main  # 同目录导入命令行入口

    raise SystemExit(main())  # 执行命令行入口并以返回值作为退出码
