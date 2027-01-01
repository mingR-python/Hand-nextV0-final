"""Display status information with Rich or ASCII fallbacks.

Rich output is used only for interactive terminals unless environment variables disable it. Spinner output writes to stderr and falls back to plain lines when animation is unavailable.
"""

from __future__ import annotations  # 启用延迟注解求值，使类型注解不在运行时被求值

import os  # 操作系统接口，用于读取环境变量
import sys  # 解释器接口，用于访问标准错误流与已加载模块
import threading  # 线程支持，用于后台线程驱动加载动画
import time  # 时间函数，用于计时与动画帧间隔
from collections.abc import Sequence  # 抽象序列类型，用于类型标注
from contextlib import contextmanager  # 上下文管理器装饰器，用于构建 building
from importlib.metadata import PackageNotFoundError, version as _pkg_version  # 包版本查询与未找到异常
from typing import Any  # 任意类型标注

import torch  # PyTorch 张量库，用于查询 CUDA 设备名称

from .globals import get_device  # 从包内全局模块获取当前计算设备

try:  # 尝试导入 Rich 库，用于美化终端输出
    from rich.align import Align  # 对齐渲染组件
    from rich.console import Console, Group  # 控制台与可组合渲染组
    from rich.panel import Panel  # 面板边框组件
    from rich.table import Table  # 表格组件
    from rich.text import Text  # 富文本组件

    _HAVE_RICH = True  # 标记 Rich 可用
except ImportError:  # 若 Rich 未安装则回退为纯文本输出
    _HAVE_RICH = False  # 标记 Rich 不可用
    Console = None  # 提供占位，避免后续引用名称时报错


# --- Capabilities & ANSI ---

RESET = "\033[0m"  # ANSI 转义码：重置终端样式
BLUE = "\033[38;5;39m"  # ANSI 转义码：蓝色前景（256 色）
GREEN = "\033[38;5;82m"  # ANSI 转义码：绿色前景（256 色）
RED = "\033[38;5;203m"  # ANSI 转义码：红色前景（256 色）

HDR_BG = "#183153"  # 面板标题背景色（深蓝）
HDR_BORD = "#2563EB"  # 面板边框颜色（亮蓝）
LBL_FG = "#60A5FA"  # 标签文字颜色（浅蓝）
HDR_FG = "white"  # 标题文字颜色（白色）


def _is_tty(file) -> bool:  # 判断给定文件流是否连接到交互式终端
    """Return whether a file stream is connected to a TTY."""
    try:  # 尝试调用 isatty 探测终端
        return bool(file.isatty())  # 是交互式终端则返回 True
    except AttributeError:  # 流对象没有 isatty 方法时视为非终端
        return False  # 回退返回 False


def _use_rich_ui() -> bool:  # 判断是否应使用 Rich 界面输出
    """Return whether Rich UI output should be used."""
    flag = os.environ.get("DEXSUITE_STATUS", "").strip().lower()  # 读取环境变量并归一化（去空格、小写）
    if flag in {"0", "false", "off"}:  # 环境变量显式关闭时
        return False  # 强制使用纯文本
    if flag in {"1", "true", "on"}:  # 环境变量显式开启时
        return _HAVE_RICH  # 仅在 Rich 可用时启用
    return _HAVE_RICH and _is_tty(sys.stderr)  # 默认：Rich 可用且 stderr 为终端


def _use_spinner() -> bool:  # 判断是否应显示动画加载指示器
    """Return whether an animated spinner should be shown."""
    flag = os.environ.get("DEXSUITE_SPINNER", "").strip().lower()  # 读取环境变量并归一化
    if flag in {"0", "false", "off"}:  # 环境变量显式关闭动画时
        return False  # 关闭动画
    return _is_tty(sys.stderr)  # 仅在 stderr 为交互式终端时启用动画


# --- Version ---


def _package_version(name: str) -> str | None:  # 查询已安装包的版本号
    try:  # 尝试从包元数据读取版本
        return _pkg_version(name)  # 返回版本字符串
    except PackageNotFoundError:  # 包未安装时
        return None  # 返回 None 表示未找到


def resolve_version() -> str:  # 解析已安装 DexSuite 包的版本号
    """Resolve the installed DexSuite package version.

    Returns:
        The package version string or "dev" if not found.
    """
    for name in ("dexsuite", "DexSuite"):  # 依次尝试两种可能的包名
        installed_version = _package_version(name)  # 查询该包名的已安装版本
        if installed_version is not None:  # 若查询到版本
            return installed_version  # 返回该版本号
    mod = sys.modules.get("dexsuite")  # 回退：取已导入的 dexsuite 模块
    v = getattr(mod, "__version__", None) if mod else None  # 读取模块的 __version__ 属性
    return v if isinstance(v, str) and v else "dev"  # 有效字符串则返回，否则返回 "dev"


# --- Pretty Labels ---

_LABEL_ALIASES = {  # 原始配置键到易读标签的映射
    "Device": "Compute Device",  # 设备 -> 计算设备
    "n_envs": "Number of Environments",  # 环境数量
    "control_hz": "Control Rate",  # 控制频率
    "substeps": "Physics Substeps",  # 物理子步数
    "Mode": "Robot Mode",  # 机器人模式
    "Robot": "Robot",  # 机器人（保持不变）
    "Controllers": "Controllers",  # 控制器（保持不变）
    "Left Robot": "Left Robot",  # 左机器人（保持不变）
    "Left Controllers": "Left Controllers",  # 左控制器（保持不变）
    "Right Robot": "Right Robot",  # 右机器人（保持不变）
    "Right Controllers": "Right Controllers",  # 右控制器（保持不变）
}  # 别名映射结束
_LABEL_ICONS = {  # 易读标签到图标字符的映射
    "Compute Device": "🖥",  # 计算设备图标（显示器）
    "Number of Environments": "∑",  # 环境数量图标（求和符号）
    "Control Rate": "⏱",  # 控制频率图标（秒表）
    "Physics Substeps": "⚙",  # 物理子步图标（齿轮）
    "Robot Mode": "🤖",  # 机器人模式图标（机器人）
}  # 图标映射结束


def _pretty_label(k: str) -> str:  # 将配置键格式化为易读标签（可能带图标）
    """Formats a configuration key into a pretty label, potentially with an icon.

    Args:
        k: The raw configuration key (e.g., "n_envs").

    Returns:
        The formatted label string (e.g., "∑ Number of Environments").
    """
    k2 = _LABEL_ALIASES.get(k, k.replace("_", " ").title())  # 查别名，未命中则下划线转空格并首字母大写
    icon = _LABEL_ICONS.get(k2, "")  # 查询对应图标，无则空串
    return f"{icon} {k2}" if icon else k2  # 有图标则前缀图标，否则返回纯标签


def _device_string() -> str:  # 返回当前计算设备的描述字符串
    """Return a descriptive string for the current compute device."""
    dev = get_device()  # 获取当前计算设备
    device_name = str(dev)  # 设备的基础字符串表示
    try:  # 尝试补充 CUDA 设备细节
        if getattr(dev, "type", None) == "cuda":  # 仅当设备为 CUDA 时
            idx = dev.index if dev.index is not None else torch.cuda.current_device()  # 设备索引，缺失则取当前设备
            name = torch.cuda.get_device_name(idx)  # 查询对应 GPU 的名称
            return f"cuda:{idx} ({name})"  # 返回 "cuda:序号 (名称)" 形式
    except (AssertionError, RuntimeError):  # CUDA 查询失败（断言或运行时错误）时
        return device_name  # 回退为基础表示
    return device_name  # 非 CUDA 设备返回基础表示


def _partition_intro_details(  # 将介绍条目拆分为紧凑表格行与独占长行
    details: Sequence[tuple[str, str]],  # 配置详情的 (键, 值) 序列
) -> tuple[list[tuple[str, str]], list[Text]]:  # 返回 (短条目列表, 长条目富文本列表)
    """Split intro details into compact-table rows and long standalone rows."""
    short_details: list[tuple[str, str]] = []  # 用于紧凑表格的短条目
    long_renderables: list[Text] = []  # 用于整行展示的长条目富文本
    long_keys = {  # 需要独占整行展示的键集合
        "Robot",  # 机器人
        "Controllers",  # 控制器
        "Left Robot",  # 左机器人
        "Left Controllers",  # 左控制器
        "Right Robot",  # 右机器人
        "Right Controllers",  # 右控制器
    }  # 长键集合结束

    for key, value in details:  # 逐条处理详情
        pretty_key = _pretty_label(key)  # 转为易读标签
        if key in long_keys:  # 长条目：生成一段富文本
            long_renderables.append(  # 追加到长条目列表
                Text.assemble(  # 组装带样式的富文本
                    (f"{pretty_key}: ", f"bold {LBL_FG}"),  # 键部分：浅蓝加粗
                    (str(value), "bold"),  # 值部分：加粗
                ),  # 结束 Text.assemble
            )  # 结束 append
        else:  # 短条目：收集到表格数据
            short_details.append((key, value))  # 追加 (键, 值)

    return short_details, long_renderables  # 返回拆分结果


# --- Intro Panel ---


def _table_2col_pairs(kv: Sequence[tuple[str, str]]) -> Table:  # 构建 2x2 键值布局的 Rich 表格
    """Builds a Rich Table grid with 4 columns for a 2x2 key-value layout.

    Args:
        kv: A sequence of (key, value) string pairs for short details.

    Returns:
        A Rich Table object.
    """
    table = Table.grid(padding=(0, 4))  # 创建无边框网格表格，列间水平内边距 4
    for _ in range(4):  # 添加 4 列（两组键值）
        table.add_column(no_wrap=True)  # 每列禁止自动换行

    items = [(_pretty_label(k), str(v)) for (k, v) in kv]  # 将键转为易读标签、值转为字符串
    if len(items) % 2 == 1:  # 条目数为奇数时
        items.append(("", ""))  # 补一个空条目，凑成 2x2 对齐

    for i in range(0, len(items), 2):  # 每两个条目组成一行
        (k1, v1), (k2, v2) = items[i], items[i + 1]  # 解包当前行的两组键值
        table.add_row(  # 向表格添加一行四列
            Text(k1, style=f"bold {LBL_FG}"),  # 第一组键：浅蓝加粗
            Text(v1, style="bold"),  # 第一组值：加粗
            Text(k2, style=f"bold {LBL_FG}"),  # 第二组键：浅蓝加粗
            Text(v2, style="bold"),  # 第二组值：加粗
        )  # 结束 add_row
    return table  # 返回构建好的表格


def show_intro(  # 显示居中的介绍面板
    *,  # 其后参数必须用关键字传入
    title: str = "DexSuite",  # 面板标题，默认 DexSuite
    subtitle: str | None = None,  # 可选副标题
    details: Sequence[tuple[str, str]] | None = None,  # 可选的配置详情键值对
) -> None:  # 无返回值
    """Display a centered introductory panel.

    Separates short details (2x2 grid) from long details (full rows).

    Args:
        title: The main title for the panel header.
        subtitle: An optional subtitle string.
        details: An optional sequence of (key, value) pairs for configuration details.
    """
    if not _use_rich_ui():  # 非 Rich 模式：纯文本输出
        print(f"=== {title} v{resolve_version()} ===")  # 打印标题与版本号
        if subtitle:  # 若有副标题
            print(subtitle)  # 打印副标题
        if details:  # 若有详情
            for k, v in details:  # 逐条打印
                print(f"  {_pretty_label(k)}: {v}")  # 缩进打印易读键与值
        return  # 纯文本模式结束

    console = Console(file=sys.stderr, force_terminal=True, soft_wrap=False)  # 创建强制终端样式的控制台，输出到 stderr

    header = Text.assemble(  # 组装标题富文本
        (" ", ""),  # 前置空格占位
        (f"{title} v{resolve_version()} ", f"bold {HDR_FG} on {HDR_BG}"),  # 标题文字：白字深蓝底加粗
    )  # 结束标题组装

    content_renderables: list[Any] = []  # 面板内容渲染项列表

    if subtitle:  # 若存在副标题
        content_renderables.append(  # 追加居中的副标题
            Align.center(Text(subtitle, style="bold", justify="center")),  # 居中加粗副标题
        )  # 结束 append
        if details:  # 副标题与详情之间
            content_renderables.append(Text())  # 追加空行分隔

    if details:  # 若有详情
        short_details, long_items_renderables = _partition_intro_details(details)  # 拆分短条目与长条目

        if short_details:  # 若有短条目
            content_renderables.append(_table_2col_pairs(short_details))  # 追加 2x2 表格
            if long_items_renderables:  # 表格后若还有长条目
                content_renderables.append(Text())  # 追加空行分隔

        content_renderables.extend(long_items_renderables)  # 追加所有长条目

    content = Group(*content_renderables) if content_renderables else ""  # 组合渲染项，空则用空字符串

    panel = Panel(content, title=header, border_style=HDR_BORD, padding=(1, 4))  # 构建带边框与内边距的面板
    console.print(Align.center(panel))  # 居中打印面板
    console.print()  # 打印一个空行


def _safe_name(x: Any, default: str = "none") -> str:  # 安全地从对象获取名称字符串
    """Safely gets a name string from an object."""
    if x is None:  # 对象为空时
        return default  # 返回默认值
    option_name = getattr(x, "name", None)  # 尝试读取对象自身的 name 属性
    if isinstance(option_name, str) and option_name:  # 若为有效非空字符串
        return option_name  # 直接返回

    controller = getattr(x, "ctrl", None)  # 尝试读取其控制器的 ctrl 属性
    if controller is not None:  # 若存在控制器
        controller_name = getattr(controller, "name", None)  # 读取控制器名称
        if isinstance(controller_name, str) and controller_name:  # 若为有效非空字符串
            return controller_name  # 返回控制器名称

    cls_name = getattr(type(x), "__name__", None)  # 回退：取对象的类名
    if cls_name and cls_name != "NoneType":  # 若类名有效且非 NoneType
        return cls_name  # 返回类名

    return str(x) if str(x) else default  # 最后回退：对象字符串表示，空则默认值


def _robot_summary(robot_options: Any) -> dict:  # 返回机器人配置选项的摘要字典
    """Return a summary dictionary for robot configuration options.

    Args:
        robot_options: The RobotOptions object.

    Returns:
        A dictionary summarizing the robot mode, components, and controllers.
    """
    typ = getattr(robot_options, "type_of_robot", "single")  # 读取机器人类型，缺省为 single
    mode_name = typ.capitalize()  # 类型首字母大写作为模式名
    summary = {"Mode": mode_name}  # 初始化摘要字典，写入模式

    if typ == "bimanual":  # 双臂模式
        left = getattr(robot_options, "left", None)  # 读取左臂配置
        right = getattr(robot_options, "right", None)  # 读取右臂配置

        if left:  # 若存在左臂配置
            left_manip = getattr(left, "manipulator", "?")  # 左臂机械臂类型
            left_grip = getattr(left, "gripper", "builtin")  # 左臂夹爪类型，缺省 builtin
            summary["Left Robot"] = f"{left_manip}+{left_grip}"  # 拼接左机器人描述
            left_manip_ctrl = _safe_name(getattr(left, "manipulator_controller", None))  # 左机械臂控制器名
            left_grip_ctrl = _safe_name(getattr(left, "gripper_controller", None))  # 左夹爪控制器名
            summary["Left Controllers"] = f"{left_manip_ctrl}/{left_grip_ctrl}"  # 拼接左控制器描述
        else:  # 无左臂配置
            summary["Left Robot"] = "?"  # 未知
            summary["Left Controllers"] = "?"  # 未知

        if right:  # 若存在右臂配置
            right_manip = getattr(right, "manipulator", "?")  # 右臂机械臂类型
            right_grip = getattr(right, "gripper", "builtin")  # 右臂夹爪类型，缺省 builtin
            summary["Right Robot"] = f"{right_manip}+{right_grip}"  # 拼接右机器人描述
            right_manip_ctrl = _safe_name(  # 右机械臂控制器名
                getattr(right, "manipulator_controller", None),  # 读取右机械臂控制器对象
            )  # 结束 _safe_name 调用
            right_grip_ctrl = _safe_name(getattr(right, "gripper_controller", None))  # 右夹爪控制器名
            summary["Right Controllers"] = f"{right_manip_ctrl}/{right_grip_ctrl}"  # 拼接右控制器描述
        else:  # 无右臂配置
            summary["Right Robot"] = "?"  # 未知
            summary["Right Controllers"] = "?"  # 未知
    else:  # 单臂模式
        single = getattr(robot_options, "single", None)  # 读取单臂配置
        if single:  # 若存在单臂配置
            manip = getattr(single, "manipulator", "?")  # 机械臂类型
            grip = getattr(single, "gripper", "builtin")  # 夹爪类型，缺省 builtin
            summary["Robot"] = f"{manip}+{grip}"  # 拼接机器人描述
            manip_ctrl = _safe_name(getattr(single, "manipulator_controller", None))  # 机械臂控制器名
            grip_ctrl = _safe_name(getattr(single, "gripper_controller", None))  # 夹爪控制器名
            summary["Controllers"] = f"{manip_ctrl}/{grip_ctrl}"  # 拼接控制器描述
        else:  # 无单臂配置
            summary["Robot"] = "?"  # 未知
            summary["Controllers"] = "?"  # 未知
    return summary  # 返回机器人摘要字典


def show_intro_env(  # 显示环境初始化的介绍面板
    *,  # 其后参数必须用关键字传入
    robot_options: Any,  # 机器人配置对象
    sim: Any,  # 仿真对象（需含 n_envs、control_hz）
    render_mode: str | None = None,  # 渲染模式（本函数中忽略）
    sim_dt: float | None = None,  # 仿真步长（本函数中忽略）
    substeps: int | None = None,  # 物理子步数
) -> None:  # 无返回值
    """Display the environment setup introductory panel.

    Args:
        robot_options: The RobotOptions object used for configuration.
        sim: The simulation object (expected to have n_envs, control_hz).
        render_mode: The rendering mode string (ignored).
        sim_dt: Simulation timestep (ignored).
        substeps: Number of physics substeps.
    """
    del render_mode, sim_dt  # 显式删除未使用的参数，避免告警
    n_envs = getattr(sim, "n_envs", "?")  # 读取环境数量，缺失用 "?"
    control_hz = getattr(sim, "control_hz", "?")  # 读取控制频率（Hz），缺失用 "?"

    robot_info = _robot_summary(robot_options)  # 生成机器人配置摘要

    details = [  # 构造要展示的详情键值列表
        ("Device", _device_string()),  # 计算设备
        ("n_envs", str(n_envs)),  # 环境数量（字符串）
        ("control_hz", f"{control_hz} Hz"),  # 控制频率，附单位 Hz
        (  # 物理子步条目（跨行元组）
            "substeps",  # 键：子步数
            str(substeps)  # 优先使用显式传入的子步数
            if substeps is not None  # 若传入了子步数
            else str(getattr(sim, "substeps", "1")),  # 否则取仿真对象的子步数，缺省 "1"
        ),  # 结束子步元组
        ("Mode", robot_info.get("Mode", "?")),  # 机器人模式
    ]  # 结束详情列表

    if robot_info.get("Mode") == "Bimanual":  # 双臂模式：补充左右臂信息
        details.extend(  # 扩展详情列表
            [  # 双臂条目列表开始
                ("Left Robot", robot_info.get("Left Robot", "?")),  # 左机器人
                ("Left Controllers", robot_info.get("Left Controllers", "?")),  # 左控制器
                ("Right Robot", robot_info.get("Right Robot", "?")),  # 右机器人
                ("Right Controllers", robot_info.get("Right Controllers", "?")),  # 右控制器
            ],  # 结束双臂条目列表
        )  # 结束 extend
    else:  # 单臂模式：补充单臂信息
        details.extend(  # 扩展详情列表
            [  # 单臂条目列表开始
                ("Robot", robot_info.get("Robot", "?")),  # 机器人
                ("Controllers", robot_info.get("Controllers", "?")),  # 控制器
            ],  # 结束单臂条目列表
        )  # 结束 extend

    show_intro(  # 调用通用介绍面板
        title="DexSuite",  # 标题
        subtitle="Welcome - initializing the DexSuite runtime",  # 副标题
        details=details,  # 上面构造的详情
    )  # 结束 show_intro 调用


# --- Spinner ---


@contextmanager  # 将函数转为上下文管理器
def building(label: str = "Building"):  # 在耗时操作期间显示加载动画
    """Context manager to display a spinner during long operations.

    Args:
        label: Text to display next to the spinner.
    """
    start = time.perf_counter()  # 记录起始高精度时间戳
    spin = _LineSpinner(label)  # 创建行内加载动画对象
    try:  # 进入上下文
        spin.start()  # 启动动画
        yield  # 将控制权交给 with 代码块
    except BaseException:  # 块内发生任何异常（含 KeyboardInterrupt）
        spin.stop(success=False, elapsed=time.perf_counter() - start)  # 以失败状态停止并显示耗时
        raise  # 重新抛出异常，不吞掉
    else:  # 块内正常结束
        spin.stop(success=True, elapsed=time.perf_counter() - start)  # 以成功状态停止并显示耗时


class _LineSpinner:  # 管理耗时操作的行内加载动画线程
    """Manage spinner-thread output for long operations."""

    FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")  # 盲文点阵旋转动画帧序列

    def __init__(self, label: str, interval: float = 0.08) -> None:  # 初始化动画对象
        self.label = label  # 动画旁的说明文字
        self.interval = float(interval)  # 每帧间隔（秒）
        self._stop = threading.Event()  # 停止信号事件
        self._thr: threading.Thread | None = None  # 后台动画线程（初始为空）
        self._animate = _use_spinner()  # 是否启用动画
        self._file = sys.stderr  # 输出目标为标准错误流

    def start(self) -> None:  # 启动加载动画
        """Starts the spinner animation in a background thread if enabled."""
        if not self._animate:  # 动画被禁用时
            self._println(f"{BLUE}… {self.label}{RESET}")  # 仅打印一行带省略号的状态
            return  # 直接返回
        if self._thr is not None:  # 线程已存在时
            return  # 避免重复启动
        self._stop.clear()  # 清除停止信号
        self._thr = threading.Thread(target=self._run, daemon=True)  # 创建守护线程运行动画循环
        self._thr.start()  # 启动线程

    def stop(self, *, success: bool, elapsed: float) -> None:  # 停止动画并打印最终状态行
        """Stops the spinner and prints the final status line.

        Args:
            success: Whether the operation succeeded (True) or failed (False).
            elapsed: The duration of the operation in seconds.
        """
        if self._animate and self._thr is not None:  # 若动画启用且线程存在
            self._stop.set()  # 发出停止信号
            self._thr.join(timeout=0.5)  # 等待线程结束（最多 0.5 秒）
        icon = "✔" if success else "✖"  # 成功打勾，失败打叉
        color = GREEN if success else RED  # 成功用绿色，失败用红色
        self._write_line(f"{icon} {self.label} ({elapsed:.2f}s)", color, final=True)  # 输出带图标与耗时的最终行

    def _run(self) -> None:  # 后台线程中的动画循环
        """Run the spinner animation loop in a background thread."""
        i = 0  # 帧索引计数器
        while not self._stop.is_set():  # 未收到停止信号时持续循环
            frame = self.FRAMES[i % len(self.FRAMES)]  # 循环取当前动画帧
            i += 1  # 索引自增
            self._write_line(f"{frame} {self.label}", BLUE, final=False)  # 重绘动画行
            time.sleep(self.interval)  # 按帧间隔休眠

    def _write_line(self, text: str, color: str, final: bool) -> None:  # 写入/覆盖动画行到 stderr
        """Writes/overwrites the spinner line to stderr."""
        msg = f"{color}{text}{RESET}"  # 为文本加上颜色与重置转义码
        self._file.write(  # 向 stderr 写入
            "\r\x1b[2K" + msg,  # 回车 + 清行 + 消息
        )  # Carriage return, erase line, write message（回车、清除整行并写入消息）
        self._file.flush()  # 立即刷新缓冲区
        if final:  # 若是最终行
            self._file.write("\n")  # 追加换行
            self._file.flush()  # 刷新缓冲区

    def _println(self, text: str) -> None:  # 向 stderr 打印普通一行（动画禁用时使用）
        """Prints a simple line to stderr (used when animation is disabled)."""
        self._file.write(text + "\n")  # 写入文本并换行
        self._file.flush()  # 刷新缓冲区


# --- Action Terms Table ---


def _pretty_action_name(name: tuple[str, ...]) -> str:  # 格式化动作段的分层名称用于展示
    """Formats an action segment's hierarchical name for display."""
    parts = list(name)  # 元组转为可变列表
    if parts and parts[-1] == "manipulator":  # 末段为 manipulator 时
        parts[-1] = "arm_action"  # 替换为 arm_action
    elif parts and parts[-1] == "gripper":  # 末段为 gripper 时
        parts[-1] = "gripper_action"  # 替换为 gripper_action
    return ".".join(parts)  # 用点号连接各段


def render_action_terms_ascii(layout: Any) -> str:  # 渲染动作布局的 ASCII 表格字符串
    """Render an ASCII table summarizing the action layout.

    Args:
        layout: The ActionLayout object.

    Returns:
        A string containing the formatted ASCII table.
    """
    title = f"Action Terms (shape: {getattr(layout, 'total_dim', '?')})"  # 表格标题，含动作总维度
    rows: list[str] = []  # 逐行收集表格文本

    max_start_idx_len = 1  # 起始索引列宽初值（至少 1）
    segments = getattr(layout, "segments", [])  # 读取动作段列表
    if segments:  # 若有动作段
        max_start_idx = max(getattr(seg, "start", 0) for seg in segments)  # 最大起始索引
        max_start_idx_len = len(str(max_start_idx))  # 其字符串长度决定列宽

    idx_width = max(5, max_start_idx_len)  # 索引列宽（至少 5）
    name_width = 20  # 名称列宽
    dim_width = 3  # 维度列宽

    header_line = (  # 表头行（跨行字符串）
        f"| {'Index':<{idx_width}} | {'Name':<{name_width}} | {'Dim':<{dim_width}} |"  # 三列表头，左对齐填充
    )  # 结束表头字符串
    sep_line = (  # 分隔线（跨行拼接）
        "+"  # 左边界
        + "-" * (idx_width + 2)  # 索引列横线
        + "+"  # 列分隔
        + "-" * (name_width + 2)  # 名称列横线
        + "+"  # 列分隔
        + "-" * (dim_width + 2)  # 维度列横线
        + "+"  # 右边界
    )  # 结束分隔线拼接
    total_width = len(sep_line) - 2  # 去掉两端各一字符的内部宽度

    rows.append("+" + "-" * total_width + "+")  # 顶部分隔线
    pad = (total_width - len(title)) // 2  # 标题左侧填充空格数
    pad_rem = total_width - len(title) - pad  # 标题右侧填充空格数
    rows.append("|" + " " * pad + title + " " * pad_rem + "|")  # 居中标题行
    rows.append(sep_line)  # 标题下分隔线
    rows.append(header_line)  # 表头
    rows.append(sep_line)  # 表头下分隔线

    for seg in segments:  # 逐段生成表格行
        start_idx = getattr(seg, "start", "?")  # 该段起始索引
        nm = _pretty_action_name(getattr(seg, "name", ()))  # 该段易读名称
        dim = getattr(seg, "width", lambda: "?")()  # 该段宽度（维度）
        # Ensure dim is handled correctly if it's not a number
        try:  # 尝试把维度转为整数
            dim_int = int(dim)  # 转整数
            dim_str = f"{dim_int:<{dim_width}}"  # 左对齐填充到维度列宽
        except (ValueError, TypeError):  # 维度无法转整数时
            dim_str = f"{'?':<{dim_width}}"  # 用问号占位并填充

        rows.append(f"| {start_idx:<{idx_width}} | {nm:<{name_width}} | {dim_str} |")  # 拼出该段数据行

    rows.append(sep_line)  # 底部分隔线
    return "\n".join(rows)  # 合并为单个字符串返回


def show_action_terms(layout: Any, *, title: str = "Action Terms") -> None:  # 显示动作布局摘要表格
    """Display a table summarizing the action layout.

    Args:
        layout: The ActionLayout object.
        title: The title for the table panel.
    """
    if not _use_rich_ui():  # 非 Rich 模式
        print(render_action_terms_ascii(layout))  # 打印 ASCII 表格
        return  # 结束

    console = Console(file=sys.stderr, force_terminal=True)  # 创建强制终端样式的控制台
    tbl = Table(show_header=True, header_style=f"bold {LBL_FG}")  # 创建带表头的表格
    tbl.add_column("Index", justify="right", no_wrap=True)  # 索引列，右对齐不换行
    tbl.add_column("Name", justify="left")  # 名称列，左对齐
    tbl.add_column("Dim", justify="right", no_wrap=True)  # 维度列，右对齐不换行

    for seg in getattr(layout, "segments", []):  # 逐段生成表格行
        start_idx = getattr(seg, "start", "?")  # 该段起始索引
        nm = _pretty_action_name(getattr(seg, "name", ()))  # 该段易读名称
        dim = getattr(seg, "width", lambda: "?")()  # 该段宽度（维度）
        # Ensure dim is a string for Rich
        try:  # 尝试把维度转为整数字符串
            dim_str = str(int(dim))  # 转整数字符串
        except (ValueError, TypeError):  # 无法转换时
            dim_str = "?"  # 用问号占位

        tbl.add_row(str(start_idx), nm, dim_str)  # 添加一行

    panel_title = Text(  # 构建面板标题富文本
        f"{title} (shape: {getattr(layout, 'total_dim', '?')})",  # 标题文字，含总维度
        style=f"bold {HDR_FG} on {HDR_BG}",  # 样式：白字深蓝底加粗
    )  # 结束 Text 构造
    block = Panel(tbl, title=panel_title, border_style=HDR_BORD, padding=(1, 2))  # 用面板包裹表格
    console.print(Align.center(block))  # 居中打印面板
