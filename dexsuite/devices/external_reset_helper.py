"""Non-blocking key-to-callback helper.

This helper polls stdin for a single keystroke and triggers a user-provided
callback. It is intended for interactive scripts and teleoperation loops.
"""
# 中文释义：非阻塞按键回调辅助工具。该工具轮询 stdin 的单个按键并触发用户提供的回调，
# 主要用于交互式脚本与遥操作循环。

from __future__ import annotations  # 启用延迟注解求值

import contextlib  # 上下文管理器工具，用于静默抑制异常
import sys  # 系统模块，用于读取标准输入与判断平台

if sys.platform == "win32":  # pragma: no cover
    # 在 Windows 平台上使用 msvcrt 读取控制台按键
    import msvcrt  # Windows 控制台 I/O 模块，提供无回显按键读取
else:  # pragma: no cover
    # 在 POSIX 平台上使用 select/termios/tty 实现非阻塞读取
    import select  # 用于对文件描述符做非阻塞就绪检查
    import termios  # 用于读取/恢复终端属性
    import tty  # 用于将终端切换为逐字符读取模式


class ExternalResetHelper:
    """Call registered callbacks when corresponding keys are pressed."""
    # 中文释义：当按下已注册的对应按键时，调用相应的回调函数。

    def __init__(self, keys: dict[str, object]):
        # 初始化：保存按键到回调的映射，并准备非阻塞读取终端状态
        self.triggers = dict(keys)  # 复制一份按键->回调映射字典
        self._enabled = bool(getattr(sys.stdin, "isatty", lambda: False)())  # 判断 stdin 是否为终端（否则禁用）
        self._fd: int | None = None  # 终端文件描述符（POSIX 用），初始为 None
        self._old_settings = None  # 原始终端属性（POSIX 用），用于退出时恢复

        if not self._enabled:  # 若 stdin 不是终端则直接返回
            return

        if sys.platform != "win32":  # 非 Windows（POSIX）平台
            self._fd = sys.stdin.fileno()  # 获取 stdin 的文件描述符
            try:  # 尝试将终端切换到逐字符读取模式
                self._old_settings = termios.tcgetattr(self._fd)  # 保存当前终端属性
                tty.setcbreak(self._fd)  # 设为 cbreak 模式，按键即时返回
            except Exception:  # 切换失败则禁用本辅助器
                self._enabled = False

    def key_pressed(self):
        """Poll stdin once and run a callback if a registered key is pressed.

        Returns:
            The pressed key, or None if no key was pressed.
        """
        # 中文释义：轮询一次 stdin；若有已注册按键被按下则执行其回调，返回按下的键，否则返回 None。
        if not self._enabled:  # 未启用时直接返回 None
            return None

        if sys.platform == "win32":  # pragma: no cover
            # Windows 分支
            if not msvcrt.kbhit():  # 若缓冲区没有待读按键
                return None  # 返回 None
            key = msvcrt.getwch()  # 读取一个宽字符按键
        else:
            # POSIX 分支
            dr, _, _ = select.select([sys.stdin], [], [], 0)  # 0 超时检查 stdin 是否可读
            if not dr:  # 无可读输入
                return None  # 返回 None
            key = sys.stdin.read(1)  # 读取一个字符

        if key not in self.triggers:  # 若该按键未注册回调
            return None  # 返回 None
        func = self.triggers[key]  # 取出该按键对应的回调
        if sys.platform != "win32":  # pragma: no cover
            termios.tcflush(sys.stdin, termios.TCIFLUSH)  # 清空输入缓冲，避免残留字符
        if callable(func):  # 若回调可调用
            func()  # 执行回调
        return key  # 返回按下的键

    def close(self) -> None:
        """Restore the terminal state (POSIX only)."""
        # 中文释义：恢复终端状态（仅 POSIX）。
        if sys.platform != "win32" and self._fd is not None and self._old_settings:  # 满足 POSIX 且已保存原设置
            with contextlib.suppress(Exception):  # 静默忽略恢复过程中的异常
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)  # 恢复原始终端属性
        self._enabled = False  # 标记为已禁用

    def __del__(self):
        """Best-effort cleanup."""
        # 中文释义：析构时尽力清理资源。
        with contextlib.suppress(Exception):  # 静默忽略清理异常
            self.close()  # 调用 close 恢复终端状态
