"""Non-blocking terminal key helper for triggering resets.

This helper is used by interactive loops to poll a single key without blocking.
It supports both POSIX terminals and Windows consoles.
"""
# 中文释义：用于触发复位的非阻塞终端按键辅助工具。该工具供交互循环非阻塞地轮询单个按键，
# 同时支持 POSIX 终端与 Windows 控制台。

from __future__ import annotations  # 启用延迟注解求值

import contextlib  # 上下文管理器工具，用于静默抑制异常
import sys  # 系统模块，用于读取标准输入与判断平台

if sys.platform == "win32":  # pragma: no cover
    # Windows 平台使用 msvcrt 读取控制台按键
    import msvcrt  # Windows 控制台 I/O 模块
else:  # pragma: no cover
    # POSIX 平台使用 select/termios/tty 实现非阻塞读取
    import select  # 用于文件描述符非阻塞就绪检查
    import termios  # 用于读取/恢复终端属性
    import tty  # 用于切换终端为逐字符读取模式


class ResetHelper:
    def __init__(self, key: str):
        # 初始化：记录触发键，并准备非阻塞终端读取
        self.trigger = str(key)  # 触发复位按键（转字符串）
        self._enabled = bool(getattr(sys.stdin, "isatty", lambda: False)())  # 判断 stdin 是否为终端
        self._fd: int | None = None  # 终端文件描述符（POSIX 用）
        self._old_settings = None  # 原始终端属性（POSIX 用）

        if not self._enabled:  # 非终端时直接返回
            return

        if sys.platform != "win32":  # 非 Windows（POSIX）平台
            self._fd = sys.stdin.fileno()  # 获取 stdin 文件描述符
            try:  # 尝试切换终端模式
                self._old_settings = termios.tcgetattr(self._fd)  # 保存当前终端属性
                tty.setcbreak(self._fd)  # 设为 cbreak 模式
            except Exception:  # 失败则禁用
                self._enabled = False

    def key_pressed(self):
        """Return True when the configured key is pressed."""
        # 中文释义：当配置的触发键被按下时返回 True。
        if not self._enabled:  # 未启用时返回 False
            return False

        if sys.platform == "win32":  # pragma: no cover
            # Windows 分支
            if not msvcrt.kbhit():  # 无待读按键
                return False  # 返回 False
            return msvcrt.getwch() == self.trigger  # 读取按键并判断是否等于触发键

        dr, _, _ = select.select([sys.stdin], [], [], 0)  # 0 超时检查 stdin 是否可读
        if not dr:  # 无可读输入
            return False  # 返回 False

        key = sys.stdin.read(1)  # 读取一个字符
        if key == self.trigger:  # 若等于触发键
            termios.tcflush(sys.stdin, termios.TCIFLUSH)  # 清空输入缓冲
            return True  # 返回 True
        return False  # 否则返回 False

    def close(self) -> None:
        """Restore the terminal state (POSIX only)."""
        # 中文释义：恢复终端状态（仅 POSIX）。
        if sys.platform != "win32" and self._fd is not None and self._old_settings:  # POSIX 且已保存原设置
            with contextlib.suppress(Exception):  # 静默忽略异常
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)  # 恢复原始终端属性
        self._enabled = False  # 标记禁用

    def __del__(self):
        """Best-effort cleanup."""
        # 中文释义：析构时尽力清理。
        with contextlib.suppress(Exception):  # 静默忽略异常
            self.close()  # 调用 close 恢复终端
