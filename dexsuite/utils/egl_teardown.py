"""Keep one renderer's teardown from breaking every other renderer in the process.

A process that builds a second env with cameras while an earlier one is still around breaks the live env's cameras
when the earlier env is freed (by ``close()`` or by the garbage collector), in three ways inside Genesis 0.4.3:

1. ``Rasterizer.destroy`` deletes its camera render targets before it makes its own context current, so their GL
   names are deleted in whichever context is current, usually the live env's (GL names are per context): the live
   env's framebuffers go and its next render fails (``glBindFramebuffer``, GL_INVALID_OPERATION).
2. The EGL platform's ``delete_context`` calls ``eglTerminate`` on the display, which EGL shares between all the
   contexts of a device in a process: every other context dies with it (``EGL_NOT_INITIALIZED``).
3. Renderers render without making their context current again, so once a teardown has switched contexts the live
   env renders into the wrong one.

`patch_genesis_egl_teardown` fixes the three: a rasterizer is torn down in its own context and the previously
current context is restored afterwards; a display is terminated only with its last context; an offscreen renderer
makes its context current before it renders. It is applied once, when DexSuite initialises Genesis.
"""
# 中文释义：避免一个渲染器销毁时破坏进程中其他渲染器。早期环境被释放时会在 Genesis 0.4.3 内通过三种方式破坏存活环境的相机，
# patch_genesis_egl_teardown 修复这三点：光栅化器在自身上下文中销毁并恢复原上下文；显示连接仅在最后一个上下文销毁时才终止；离屏渲染前先使自身上下文成为当前。

from __future__ import annotations  # 启用延迟注解求值

import ctypes  # 用于 EGL 句柄指针转换
from collections import Counter  # 计数容器，统计每个显示的存活上下文数
from typing import Any  # 任意类型占位

_LIVE: Counter = Counter()  # 每个 EGL 显示的存活上下文计数


def _handle(value: Any) -> int | None:
    """A hashable identity for an EGL handle (a ctypes pointer)."""
    # 中文释义：取得 EGL 句柄（ctypes 指针）的可哈希标识。
    if value is None:  # 空句柄
        return None  # 返回 None
    try:  # 尝试按指针转换
        return ctypes.cast(value, ctypes.c_void_p).value  # 转 void 指针并取其整数值
    except (TypeError, ctypes.ArgumentError):  # 转换失败
        raw = getattr(value, "value", None)  # 退而取对象 .value 属性
        return raw if isinstance(raw, int) else None  # 是整数则返回，否则 None


def _patch_platform(egl_module) -> None:
    platform = egl_module.EGLPlatform  # 取 EGL 平台类
    original_init = platform.init_context  # 保存原始 init_context 方法

    def init_context(self, *args, **kwargs):  # 包装后的上下文初始化
        original_init(self, *args, **kwargs)  # 调用原始初始化
        key = _handle(getattr(self, "_egl_display", None))  # 取显示句柄标识
        if key is not None:  # 若存在有效显示
            _LIVE[key] += 1  # 该显示存活上下文计数加一

    def delete_context(self):  # 包装后的上下文销毁
        from OpenGL.EGL import eglDestroyContext, eglTerminate  # 导入 EGL 销毁与终止函数

        display = getattr(self, "_egl_display", None)  # 取显示句柄
        if display is None:  # 无显示则无需清理
            return  # 直接返回
        if getattr(self, "_egl_context", None) is not None:  # 若上下文存在
            eglDestroyContext(display, self._egl_context)  # 销毁上下文
            self._egl_context = None  # 清空引用
        key = _handle(display)  # 取显示句柄标识
        if key is None:  # 未知句柄：沿用 Genesis 原行为
            eglTerminate(display)  # 直接终止显示
        else:  # 已知句柄
            _LIVE[key] -= 1  # 存活计数减一
            if _LIVE[key] <= 0:  # 若为最后一个上下文
                del _LIVE[key]  # 从计数中删除
                eglTerminate(display)  # 终止显示
        self._egl_display = None  # 清空显示引用

    platform.init_context = init_context  # 替换初始化方法
    platform.delete_context = delete_context  # 替换销毁方法


def _patch_rasterizer(rasterizer_module) -> None:
    rasterizer = rasterizer_module.Rasterizer  # 取光栅化器类
    original_destroy = rasterizer.destroy  # 保存原始 destroy 方法

    def destroy(self):  # 包装后的销毁方法
        from OpenGL import EGL  # 导入 OpenGL EGL

        renderer = getattr(self, "_renderer", None)  # 取内部渲染器
        own = (  # 计算本光栅化器所属的平台（仅离屏渲染器有）
            getattr(renderer, "_platform", None)
            if getattr(self, "_offscreen", False)
            else None
        )
        if own is None or getattr(own, "_egl_context", None) is None:  # 无平台或上下文缺失
            return original_destroy(self)  # 走原始销毁
        previous = (  # 记录销毁前当前 EGL 上下文状态
            EGL.eglGetCurrentDisplay(),  # 当前显示
            EGL.eglGetCurrentSurface(EGL.EGL_DRAW),  # 当前绘制表面
            EGL.eglGetCurrentSurface(EGL.EGL_READ),  # 当前读取表面
            EGL.eglGetCurrentContext(),  # 当前上下文
        )
        own_context = _handle(own._egl_context)  # 所属上下文标识
        own.make_current()  # 使所属上下文成为当前（相机目标在拥有它的上下文中删除）
        try:  # 在 try 中销毁
            return original_destroy(self)  # 执行原始销毁
        finally:  # 无论结果
            if (  # 仅当原上下文仍在且显示仍存活时恢复
                _handle(previous[3]) not in (None, 0, own_context)
                and _handle(previous[0]) in _LIVE
            ):
                EGL.eglMakeCurrent(*previous)  # 恢复之前的 EGL 上下文

    rasterizer.destroy = destroy  # 替换销毁方法


def _patch_offscreen(offscreen_module) -> None:
    offscreen = offscreen_module.OffscreenRenderer  # 取离屏渲染器类
    original_render = offscreen.render  # 保存原始 render 方法

    def render(self, *args, **kwargs):  # 包装后的渲染方法
        platform = getattr(self, "_platform", None)  # 取所属平台
        if platform is not None and getattr(platform, "_egl_context", None) is not None:  # 存在有效上下文
            platform.make_current()  # 渲染前先使自身上下文成为当前
        return original_render(self, *args, **kwargs)  # 执行原始渲染

    offscreen.render = render  # 替换渲染方法


def patch_genesis_egl_teardown() -> bool:
    """Patch Genesis's offscreen EGL rendering so freeing one env leaves the other envs' cameras working.

    Returns:
        True when the patch is in place, False when this install has no EGL rendering to patch.
    """
    # 中文释义：修补 Genesis 离屏 EGL 渲染，使释放一个环境不影响其他环境的相机。
    try:  # 尝试导入需要修补的模块
        from genesis.ext.pyrender import offscreen as offscreen_module  # 离屏渲染器模块
        from genesis.ext.pyrender.platforms import egl as egl_module  # EGL 平台模块
        from genesis.vis import rasterizer as rasterizer_module  # 光栅化器模块
    except Exception:  # noqa: BLE001 - no EGL/OpenGL in this install, nothing to patch  # 本安装无 EGL/OpenGL，无需修补
        return False  # 返回 False
    if getattr(egl_module.EGLPlatform, "_dexsuite_teardown_patch", False):  # 已打过补丁
        return True  # 直接返回 True
    _patch_platform(egl_module)  # 修补 EGL 平台
    _patch_rasterizer(rasterizer_module)  # 修补光栅化器
    _patch_offscreen(offscreen_module)  # 修补离屏渲染器
    egl_module.EGLPlatform._dexsuite_teardown_patch = True  # 标记已修补
    return True  # 返回 True
