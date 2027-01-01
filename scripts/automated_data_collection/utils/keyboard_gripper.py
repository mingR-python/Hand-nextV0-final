"""Asynchronous keyboard gripper override for automated collectors."""  # 模块文档字符串：异步键盘夹爪覆盖
# 中文释义：供自动化采集器使用的异步键盘夹爪覆盖控制。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
from collections.abc import Callable  # 导入可调用对象抽象基类用于类型标注
from dataclasses import dataclass, field  # 数据类装饰器与字段声明
from typing import Any  # 任意类型标注


@dataclass  # 数据类装饰器，自动生成初始化等方法
class KeyboardGripperControl:  # 键盘夹爪控制状态类
    # 中文释义：维护非阻塞的键盘夹爪开合状态。
    """Maintain a non-blocking keyboard-controlled gripper alpha.

    DexSuite's `Keyboard` device owns an async listener, so polling
    `alpha_for_step()` does not block the scripted arm trajectory. The returned
    alpha replaces only the scripted gripper command; the arm target sequence is
    left unchanged.
    """
    # 中文释义：维护一个非阻塞、由键盘控制的夹爪开合值（alpha）。DexSuite 的 Keyboard 设备自带异步监听器，
    # 因此轮询 alpha_for_step() 不会阻塞脚本化的机械臂轨迹；返回的 alpha 只替换脚本化夹爪指令，机械臂目标序列保持不变。

    enabled: bool  # 是否启用键盘控制
    control_hz: int  # 控制频率（赫兹）
    speed: float  # 夹爪 alpha 每秒变化速度
    initial_alpha: float  # 初始夹爪 alpha
    layout: str  # 键盘布局
    invert: bool = False  # 是否反转夹爪指令符号
    alpha: float = field(init=False)  # 当前夹爪 alpha（后初始化）
    keyboard: Any | None = field(default=None, init=False)  # 键盘设备实例（后初始化）

    def __post_init__(self) -> None:  # 数据类初始化后钩子
        """Clamp the initial manual gripper state."""  # 文档字符串：钳制初始手动夹爪状态
        # 中文释义：把初始手动夹爪状态钳制到 [0,1] 区间。
        self.alpha = _clamp01(self.initial_alpha)  # 钳制初始 alpha

    @classmethod  # 类方法装饰器
    def from_args(cls, args: argparse.Namespace) -> KeyboardGripperControl:  # 由命令行参数构建控制状态
        """Build a control state from common CLI arguments."""  # 文档字符串：从通用 CLI 参数构建
        # 中文释义：从通用命令行参数构建控制状态。
        return cls(  # 构造并返回控制状态
            enabled=getattr(args, "gripper_mode", "auto") == "keyboard",  # 模式为 keyboard 时启用
            control_hz=max(int(getattr(args, "control_hz", 20)), 1),  # 控制频率（至少 1）
            speed=max(float(getattr(args, "keyboard_gripper_speed", 1.0)), 0.0),  # 速度（非负）
            initial_alpha=float(getattr(args, "keyboard_gripper_initial_alpha", 0.0)),  # 初始 alpha
            layout=str(getattr(args, "keyboard_layout", "qwerty")),  # 键盘布局
            invert=bool(getattr(args, "keyboard_gripper_invert", False)),  # 是否反转
        )  # 结束构造参数

    def start(self) -> None:  # 启动异步键盘监听器
        """Start the async keyboard listener when keyboard mode is enabled."""  # 文档字符串：按键模式启用时启动
        # 中文释义：键盘模式启用时启动异步键盘监听器。
        if not self.enabled or self.keyboard is not None:  # 未启用或已创建则直接返回
            return  # 无需重复启动监听器
        from dexsuite.devices import Keyboard  # 导入 DexSuite 键盘设备
        from dexsuite.devices.keyboard import MAPPING_AZERTY, MAPPING_QWERTY  # 导入键盘映射表

        mapping = MAPPING_QWERTY if self.layout == "qwerty" else MAPPING_AZERTY  # 按布局选择映射表
        self.keyboard = Keyboard(  # 创建键盘设备
            controller="OSCPose",  # 控制器类型
            normalized=True,  # 归一化输出
            pos_sens=1.0,  # 位置灵敏度
            rot_sens=1.0,  # 姿态灵敏度
            mapping=mapping,  # 键盘映射
            gripper=True,  # 启用夹爪控制
        )  # 结束 Keyboard 设备参数
        print(  # 打印键盘控制启用信息
            "keyboard_gripper=on keys=o/p adjust gripper "  # 提示按键 o/p 调节夹爪
            f"initial_alpha={self.alpha:.3f} speed={self.speed:.3f}/s",  # 显示初始 alpha 与速度
        )  # 结束 print 参数

    def alpha_for_step(self, scripted_alpha: float) -> float:  # 计算本步使用的夹爪 alpha
        """Return the gripper alpha to use for the next environment step."""  # 文档字符串：返回下一步 alpha
        # 中文释义：返回下一步环境交互使用的夹爪 alpha。
        if not self.enabled:  # 未启用时
            return _clamp01(scripted_alpha)  # 直接返回脚本化 alpha
        if self.keyboard is None:  # 键盘尚未创建
            self.start()  # 启动键盘
        command = self.keyboard.get_action() if self.keyboard is not None else {}  # 读取键盘动作
        if _first_float(command.get("reset", [0.0])) != 0.0:  # 收到复位指令
            self.alpha = _clamp01(scripted_alpha)  # 复位到脚本化 alpha
            return self.alpha  # 返回复位后的 alpha

        delta = _first_float(command.get("gripper", [0.0]))  # 读取夹爪增量指令
        if self.invert:  # 若需反转
            delta = -delta  # 取反增量
        self.alpha = _clamp01(self.alpha + delta * self.speed / float(self.control_hz))  # 按速度积分更新 alpha
        return self.alpha  # 返回更新后的 alpha

    def close(self) -> None:  # 关闭键盘监听器
        """Stop the keyboard listener if it was created."""  # 文档字符串：若已创建则停止监听
        # 中文释义：若已创建键盘监听器则停止。
        if self.keyboard is None:  # 未创建则直接返回
            return  # 无键盘设备时无需关闭
        listener = getattr(self.keyboard, "listener", None)  # 获取监听器
        if listener is not None:  # 监听器存在
            listener.stop()  # 停止监听
        self.keyboard = None  # 清空键盘引用


def add_keyboard_gripper_args(  # 注册键盘夹爪相关的 CLI 参数
    parser: argparse.ArgumentParser,  # 目标参数解析器
    *,  # 以下为仅关键字参数
    include_mode: bool = True,  # 是否注册夹爪模式参数
) -> None:  # 无返回值
    """Register shared keyboard gripper CLI flags."""  # 文档字符串：注册共用键盘夹爪参数
    # 中文释义：注册共用的键盘夹爪命令行参数。
    if include_mode:  # 若需要注册模式参数
        parser.add_argument(  # 注册夹爪模式参数
            "--gripper-mode",  # 参数名：夹爪模式
            choices=("auto", "keyboard"),  # 可选值：自动或键盘
            default="auto",  # 默认自动模式
            help="auto follows the script; keyboard replaces the gripper slice from o/p input.",  # 帮助文本
        )  # 结束该参数注册
    parser.add_argument(  # 注册键盘布局参数
        "--keyboard-layout",  # 参数名：键盘布局
        choices=("qwerty", "azerty"),  # 可选值：QWERTY 或 AZERTY
        default="qwerty",  # 默认 QWERTY
        help="Keyboard layout used by the DexSuite Keyboard device.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 注册键盘夹爪速度参数
        "--keyboard-gripper-speed",  # 参数名：夹爪速度
        type=float,  # 参数类型为浮点
        default=1.0,  # 默认每秒变化 1.0
        help="Manual gripper alpha change per second while holding o/p.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 注册初始 alpha 参数
        "--keyboard-gripper-initial-alpha",  # 参数名：初始 alpha
        type=float,  # 参数类型为浮点
        default=0.0,  # 默认完全张开
        help="Initial manual gripper alpha, where 0 is open and 1 is closed.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 注册是否反转参数
        "--keyboard-gripper-invert",  # 参数名：是否反转夹爪指令
        action="store_true",  # 作为布尔开关
        help="Invert the sign of the o/p gripper command if the layout feels reversed.",  # 帮助文本
    )  # 结束该参数注册


def wrap_step_target_for_keyboard(  # 用键盘控制包装步骤目标函数
    fn: Callable,  # 原始步骤目标函数
    gripper_control: KeyboardGripperControl,  # 键盘夹爪控制状态
) -> Callable:  # 返回包装后的可调用对象
    """Wrap a direct collector `_step_target` with keyboard gripper control."""  # 文档字符串：包装步骤目标
    # 中文释义：用键盘夹爪控制包装直接采集器的 _step_target 函数。
    if not gripper_control.enabled:  # 未启用键盘控制时
        return fn  # 直接返回原函数

    def wrapped(  # 定义包装函数
        env,  # 环境对象
        obs: dict,  # 观测字典
        slices,  # 动作切片
        low,  # 动作下界
        high,  # 动作上界
        logger,  # 记录器
        frame,  # 坐标系变换
        tcp_target,  # TCP 目标
        *,  # 以下为仅关键字参数
        grip_alpha: float,  # 脚本化夹爪 alpha
        trace,  # 轨迹记录器
        episode: int,  # 回合编号
        step_idx: int,  # 步编号
        phase: str,  # 阶段名
    ):  # 结束包装函数参数列表
        return fn(  # 调用原函数并额外传入键盘控制对象
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 日志记录器
            frame,  # 坐标系变换
            tcp_target,  # TCP 目标位姿
            grip_alpha=grip_alpha,  # 脚本化夹爪 alpha
            trace=trace,  # 轨迹记录器
            episode=episode,  # 回合编号
            step_idx=step_idx,  # 步编号
            phase=phase,  # 阶段名
            gripper_control=gripper_control,  # 键盘夹爪控制对象
        )  # 结束原函数调用

    return wrapped  # 返回包装函数


def _first_float(value: Any) -> float:  # 提取序列中的首个浮点数
    try:  # 尝试提取首个数值
        return float(value[0])  # 取首个元素并转 float
    except (IndexError, KeyError, TypeError, ValueError):  # 索引/类型等异常
        return 0.0  # 兜底返回 0.0


def _clamp01(value: float) -> float:  # 将数值钳制到 [0,1]
    return max(0.0, min(1.0, float(value)))  # 将数值钳制到 [0,1] 区间
