"""Build DexSuite environments from task names and configuration options.

Environment creation accepts either direct keyword options or options objects.
Genesis is initialized lazily on the global device, and construction temporarily
uses a real stderr stream when notebook streams do not expose file descriptors.
"""
# 模块功能：根据任务名称与配置选项构建 DexSuite 环境；Genesis 延迟初始化，并在构造时临时使用真实 stderr。

from __future__ import annotations  # 启用延迟注解求值，允许注解中使用前向引用

import contextlib  # 提供上下文管理器工具（此处用于 contextmanager 装饰器）
import inspect  # 提供运行时对象内省能力（此处用于查看环境构造函数签名）
import sys  # 提供系统相关功能（此处用于访问标准 stderr 流）

from dexsuite.core.registry import ENV_REG  # 导入全局环境注册表（任务名 -> 环境类）
from dexsuite.options.builders import build_make_options, normalize_make_options  # 导入选项对象的规范化与构建函数
from dexsuite.utils import get_device  # 导入获取全局计算设备的函数
from dexsuite.utils.egl_teardown import patch_genesis_egl_teardown  # 导入修补 Genesis EGL 清理逻辑的函数

_GENESIS_STATE = {"ready": False}  # 进程内 Genesis 初始化状态（是否已就绪）


def _has_fileno(stream: object) -> bool:  # 判断流对象是否暴露 fileno 文件描述符
    try:  # 尝试访问
        stream.fileno()  # 调用流的 fileno 方法
    except (AttributeError, OSError, ValueError):  # 不支持 fileno 或调用失败
        return False  # 无文件描述符
    else:  # 调用成功
        return True  # 有文件描述符


@contextlib.contextmanager
def _ensure_stderr_fileno() -> None:
    """Use a real stderr while importing or constructing Genesis objects.

    Genesis may access the file descriptor behind stderr during initialization.
    In notebook environments this context temporarily swaps in `sys.__stderr__`
    when available, then restores the original stream before returning.
    """
    # 中文释义：在导入/构造 Genesis 对象期间确保 stderr 具备真实文件描述符；必要时临时替换为 sys.__stderr__。
    if _has_fileno(sys.stderr):  # 当前 stderr 已有文件描述符
        yield  # 无需替换，直接进入上下文
        return  # 提前返回

    original = sys.stderr  # 保存原 stderr 以便恢复
    fallback = getattr(sys, "__stderr__", None)  # 取真实的底层 stderr（若存在）
    if fallback is not None and _has_fileno(fallback):  # 后备流存在且有文件描述符
        sys.stderr = fallback  # 将 stderr 临时切换为真实流
        try:  # 执行上下文体
            yield  # 让出控制权给 with 块
        finally:  # 无论成功失败
            sys.stderr = original  # 恢复原 stderr
        return  # 返回

    yield  # 没有可用后备流，按原样执行


# Genesis may redirect libc stderr at import-time, which fails in notebooks
# (ipykernel stderr does not implement fileno()).
# 中文释义：Genesis 在导入时可能重定向 libc stderr，笔记本环境会失败（ipykernel 的 stderr 未实现 fileno）。
with _ensure_stderr_fileno():  # 在确保 stderr 可用的上下文中导入
    import genesis as gs  # 导入 Genesis 仿真库


def _lazy_init_genesis(*, performance_mode: bool, precision: str = "32") -> None:  # 延迟初始化 Genesis（幂等）
    if _GENESIS_STATE["ready"]:  # 已经初始化过
        if precision != _GENESIS_STATE.get("precision", "32"):  # 精度与首次初始化不一致
            raise RuntimeError("Genesis precision cannot change within a process; start a new worker.")  # 精度不可在进程内更改，报错
        return  # 已就绪且精度一致，直接返回
    patch_genesis_egl_teardown()  # 修补 EGL 清理逻辑
    if gs._initialized:  # 调用方已提前初始化（在 ds.make 之前调用 gs.init）
        _GENESIS_STATE["ready"] = True  # 标记已就绪
        _GENESIS_STATE["precision"] = precision  # 记录精度
        return  # 直接复用调用方初始化
    dev = get_device()  # 获取全局计算设备
    gs.init(  # 初始化 Genesis
        backend=gs.gpu if dev.type == "cuda" else gs.cpu,  # CUDA 设备用 GPU 后端，否则 CPU
        logging_level="error",  # 日志级别设为 error
        performance_mode=performance_mode,  # 是否启用性能模式
        theme="dark",  # 界面主题
        precision=precision,  # 浮点精度
    )
    _GENESIS_STATE["ready"] = True  # 标记已就绪
    _GENESIS_STATE["precision"] = precision  # 记录精度


__all__ = ["make"]  # 公开接口列表，仅暴露 make


def make(task: str, /, **kw):  # noqa: C901  创建已注册的 DexSuite 环境（task 为位置参数）
    """Create a registered DexSuite environment.

    Direct keyword options are resolved into option objects before the
    environment is constructed. Unknown task names fail before Genesis
    initialization, while unsupported environment constructor keywords fail with
    a `TypeError`.

    Args:
        task: Registered task name to instantiate.
        kw: Direct options or options objects accepted by DexSuite builders.

    Returns:
        Constructed environment instance for the requested task.

    Raises:
        TypeError: When `task` is not a string or the selected environment does not accept a requested keyword.
        ValueError: When `task` is not present in the environment registry.
    """
    # 中文释义：创建已注册的环境；先把关键字选项解析成选项对象，再构造环境；未知任务名或非法关键字会报错。
    kw = normalize_make_options(kw)  # 将传入关键字规范化为标准选项对象
    if not isinstance(task, str):  # 任务名必须是字符串
        raise TypeError("task must be a string.")  # 非字符串则抛 TypeError
    env_cls = ENV_REG.get(task.lower())  # 按小写任务名查注册表获取环境类
    if env_cls is None:  # 未注册的任务名
        available = ", ".join(sorted(ENV_REG)) or "<none>"  # 列出所有可用任务名（空则占位符）
        raise ValueError(  # 抛 ValueError
            f"Unknown task '{task}'. Available tasks: {available}.",  # 提示未知任务及可用列表
        )
    robot, cameras, sim, render_mode = build_make_options(kw)  # 从选项构建机器人/相机/仿真/渲染模式对象
    _lazy_init_genesis(performance_mode=sim.performance_mode, precision=sim.precision)  # 按配置延迟初始化 Genesis

    # Introspect env signature
    # 中文释义：内省环境类的构造函数签名
    sig = inspect.signature(env_cls)  # 获取环境类构造函数签名
    params = sig.parameters  # 取出参数字典
    accepted = set(params.keys())  # 收集可接受的参数名集合
    accepts_kwargs = any(  # 判断是否接受任意关键字参数
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()  # 是否存在 **kwargs 参数
    )
    call: dict[str, object] = {}  # 待传入环境构造函数的关键字参数字典

    # Pass resolved options objects to environments that accept them.
    # 中文释义：把解析好的选项对象传给接受它们的构造参数
    if "robot" in accepted:  # 构造函数接受 robot 参数
        call["robot"] = robot  # 传入机器人对象
    if "cameras" in accepted:  # 构造函数接受 cameras 参数
        call["cameras"] = cameras  # 传入相机对象
    if "sim" in accepted:  # 构造函数接受 sim 参数
        call["sim"] = sim  # 传入仿真对象
    if "render_mode" in accepted:  # 构造函数接受 render_mode 参数
        call["render_mode"] = render_mode  # 传入渲染模式
    if "camera_gui" in kw:  # 调用方显式提供了 camera_gui
        if "camera_gui" not in accepted and not accepts_kwargs:  # 构造函数不接受且无 **kwargs
            raise TypeError(f"{env_cls.__name__} does not accept camera_gui.")  # 抛 TypeError 说明不支持
        call["camera_gui"] = kw["camera_gui"]  # 传入 camera_gui 选项

    # If an environment accepts explicit timing knobs, derive them from sim.
    # 中文释义：若环境接受显式时间参数，则从 sim 配置推导
    if "sim_dt" in accepted and "sim_dt" not in call:  # 接受 sim_dt 且尚未传入
        call["sim_dt"] = 1.0 / float(sim.control_hz)  # 由控制频率推导仿真步长
    if "substeps" in accepted and "substeps" not in call:  # 接受 substeps 且尚未传入
        call["substeps"] = 1  # 默认子步数为 1
    if "horizon" in accepted and "horizon" not in call:  # 接受 horizon 且尚未传入
        call["horizon"] = 200  # 默认回合长度为 200 步

    with _ensure_stderr_fileno():  # 在确保 stderr 可用的上下文中构造
        return env_cls(**call)  # 实例化并返回环境
