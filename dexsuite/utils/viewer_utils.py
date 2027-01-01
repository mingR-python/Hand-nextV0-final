"""Interactive-viewer-only rendering tweaks; recorded camera images are left untouched."""
# 中文释义：仅调整交互式查看器的渲染效果，录制的相机图像不受影响。

from __future__ import annotations  # 启用延迟注解求值

_STATE_ATTR = "_dexsuite_viewer_shadows"  # 用于在查看器对象上挂载阴影开关状态的属性名


def set_viewer_shadows(scene, enabled: bool) -> bool:
    """Show or hide cast shadows in the interactive viewer window only.

    Genesis draws the on-screen frame and every camera image (``viewer.render_offscreen``)
    through the same ``pyrender.Viewer._render`` and the same ``render_flags["shadows"]``
    entry; ``render_flags["offscreen"]`` is what tells the two passes apart. The on-screen
    pass is wrapped so the flag is cleared for it alone, under the viewer's render lock,
    and restored afterwards, so camera renders keep ``VisOptions.shadow``.

    Args:
        scene: Built ``gs.Scene``. Without a live viewer (render_mode "rgb_array"/None)
            this is a no-op.
        enabled: False hides viewer shadows, True shows them again.

    Returns:
        True when a viewer was configured, False when there is none. Idempotent.
    """
    # 中文释义：仅在交互式查看器窗口内显示/隐藏投影阴影。屏幕上帧与相机图像共用同一渲染路径与 render_flags["shadows"]，
    # 通过 render_flags["offscreen"] 区分两次绘制；包裹屏幕绘制过程，在查看器渲染锁内单独关闭阴影标志并随后恢复。
    viewer = getattr(getattr(scene, "viewer", None), "_pyrender_viewer", None)  # 取出场景底层的 pyrender 查看器对象
    if viewer is None:  # 若无活动查看器（rgb_array/None 渲染模式）
        return False  # 直接返回 False 表示无操作
    state = getattr(viewer, _STATE_ATTR, None)  # 读取此前保存的阴影状态
    if state is None:  # 首次调用时尚未挂载状态
        state = {"enabled": True}  # 初始化状态，默认启用阴影
        original_render = viewer._render  # 保存原始渲染方法

        def _render(*args, **kwargs):  # 包装后的渲染方法
            flags = viewer.render_flags  # 取当前渲染标志字典
            if state["enabled"] or flags["offscreen"]:  # 若阴影已启用或本次是离屏相机渲染
                return original_render(*args, **kwargs)  # 直接走原始渲染，不做改动
            saved = flags["shadows"]  # 保存当前阴影标志
            flags["shadows"] = False  # 关闭屏幕帧的阴影
            try:  # 在 try 中渲染以确保恢复标志
                return original_render(*args, **kwargs)  # 渲染屏幕帧
            finally:  # 无论成功与否
                flags["shadows"] = saved  # 恢复阴影标志

        setattr(viewer, _STATE_ATTR, state)  # 将状态挂到查看器对象
        viewer._render = _render  # 用包装方法替换原始渲染方法
    state["enabled"] = bool(enabled)  # 更新启用开关
    return True  # 返回 True 表示查看器已配置
