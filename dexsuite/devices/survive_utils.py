from __future__ import annotations  # 启用延迟注解求值

import threading  # 线程模块，用于加锁与后台轮询线程
import time  # 时间模块，用于超时与休眠
from typing import Any, Sequence  # 引入 Any 与 Sequence 类型标注

try:  # 尝试导入 pysurvive（libsurvive 的 Python 绑定）
    import pysurvive  # type: ignore
except Exception as _e:  # pragma: no cover
    # 导入失败时置 None 并记录错误，使模块仍可被导入
    pysurvive = None  # type: ignore[assignment]
    _PYSURVIVE_IMPORT_ERROR: Exception | None = _e  # 保存导入错误
else:  # pragma: no cover
    # 导入成功时清空错误标记
    _PYSURVIVE_IMPORT_ERROR = None


def _require_pysurvive():
    # 确保 pysurvive 可用，否则抛错
    if pysurvive is None:  # pragma: no cover
        raise RuntimeError(  # 未安装则抛出运行时错误
            "Vive device support requires 'pysurvive' and a working libsurvive setup.",
        ) from _PYSURVIVE_IMPORT_ERROR
    return pysurvive  # 返回 pysurvive 模块


def _decode_text(value: Any) -> str | None:
    # 将任意值解码为去空白的非空字符串，否则返回 None
    if value is None:  # 空值
        return None  # 返回 None
    if isinstance(value, bytes):  # 字节类型
        value = value.decode("utf-8", errors="ignore")  # 解码为字符串
    text = str(value).strip()  # 转字符串并去除首尾空白
    return text or None  # 空字符串则返回 None


def _float_tuple(values: Any, length: int) -> tuple[float, ...] | None:
    # 把序列转换为指定长度的浮点元组，失败返回 None
    if values is None:  # 空值
        return None  # 返回 None
    try:  # 尝试按索引访问转换
        return tuple(float(values[i]) for i in range(length))  # 逐项转 float
    except Exception:  # 索引访问失败
        try:  # 尝试转为列表再转换
            seq = list(values)  # 转列表
            if len(seq) < length:  # 长度不足
                return None  # 返回 None
            return tuple(float(seq[i]) for i in range(length))  # 逐项转 float
        except Exception:  # 仍失败
            return None  # 返回 None


def _object_name(raw_object: Any) -> str | None:
    # 读取 pysurvive 对象名并解码为字符串
    try:  # 尝试调用 Name()
        return _decode_text(raw_object.Name())  # 调用并解码
    except Exception:  # 失败
        return None  # 返回 None


def _object_pose(
    raw_object: Any,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]] | None:
    # 读取 pysurvive 对象位姿（位置 + 四元数）
    try:  # 尝试调用 Pose()
        pose, _timestamp = raw_object.Pose()  # 解包位姿对象与时间戳（忽略时间戳）
    except Exception:  # 失败
        return None  # 返回 None

    pos = _float_tuple(getattr(pose, "Pos", None), 3)  # 提取 3 维位置
    quat = _float_tuple(getattr(pose, "Rot", None), 4)  # 提取 4 维旋转四元数
    if pos is None or quat is None:  # 任一缺失
        return None  # 返回 None
    return pos, quat  # 返回 (位置, 四元数)


def _simple_object_ptr(raw_object: Any) -> Any:
    # 提取 pysurvive 对象的底层指针
    return getattr(raw_object, "ptr", None)  # 返回 ptr 属性或 None


def _simple_object_type(raw_object: Any) -> int | None:
    # 读取 pysurvive 简单对象的类型
    ps = pysurvive  # 取 pysurvive 模块
    ptr = _simple_object_ptr(raw_object)  # 取对象指针
    if ps is None or ptr is None:  # 模块或指针缺失
        return None  # 返回 None
    try:  # 尝试调用类型查询
        return int(ps.survive_simple_object_get_type(ptr))  # 返回对象类型
    except Exception:  # 失败
        return None  # 返回 None


def _simple_object_subtype(raw_object: Any) -> int | None:
    # 读取 pysurvive 简单对象的子类型
    ps = pysurvive  # 取 pysurvive 模块
    ptr = _simple_object_ptr(raw_object)  # 取对象指针
    if ps is None or ptr is None:  # 模块或指针缺失
        return None  # 返回 None
    try:  # 尝试调用子类型查询
        return int(ps.survive_simple_object_get_subtype(ptr))  # 返回子类型
    except Exception:  # 失败
        return None  # 返回 None


def _simple_button_mask(raw_object: Any) -> int | None:
    # 读取 pysurvive 简单对象的按钮位掩码
    ps = pysurvive  # 取 pysurvive 模块
    ptr = _simple_object_ptr(raw_object)  # 取对象指针
    if ps is None or ptr is None:  # 模块或指针缺失
        return None  # 返回 None
    try:  # 尝试调用按钮掩码查询
        return int(ps.survive_simple_object_get_button_mask(ptr))  # 返回按钮掩码
    except Exception:  # 失败
        return None  # 返回 None


def _simple_touch_mask(raw_object: Any) -> int | None:
    # 读取 pysurvive 简单对象的触摸位掩码
    ps = pysurvive  # 取 pysurvive 模块
    ptr = _simple_object_ptr(raw_object)  # 取对象指针
    if ps is None or ptr is None:  # 模块或指针缺失
        return None  # 返回 None
    try:  # 尝试调用触摸掩码查询
        return int(ps.survive_simple_object_get_touch_mask(ptr))  # 返回触摸掩码
    except Exception:  # 失败
        return None  # 返回 None


def _simple_axis(raw_object: Any, axis_id: int) -> float | None:
    # 读取 pysurvive 简单对象指定轴的输入值
    ps = pysurvive  # 取 pysurvive 模块
    ptr = _simple_object_ptr(raw_object)  # 取对象指针
    if ps is None or ptr is None:  # 模块或指针缺失
        return None  # 返回 None
    try:  # 尝试调用轴输入查询
        return float(ps.survive_simple_object_get_input_axis(ptr, axis_id))  # 返回该轴输入值
    except Exception:  # 失败
        return None  # 返回 None


def _mask_has(mask: int | None, button_id: int) -> bool:
    # 判断位掩码中某个按钮位是否置位
    if mask is None:  # 掩码为空
        return False  # 返回 False
    return bool(mask & (1 << int(button_id)))  # 检查第 button_id 位


def _object_is_controller_like(raw_object: Any) -> bool:
    # 判断对象是否为控制器类设备
    ps = pysurvive  # 取 pysurvive 模块
    if ps is None:  # 模块缺失
        return False  # 返回 False

    object_type = _simple_object_type(raw_object)  # 读取对象类型
    if object_type == int(ps.SURVIVE_OBJECT_TYPE_CONTROLLER):  # 类型为控制器
        return True  # 返回 True

    subtype = _simple_object_subtype(raw_object)  # 读取子类型
    return subtype in {  # 判断子类型是否属于控制器类
        int(ps.SURVIVE_OBJECT_SUBTYPE_WAND),  # 普通手柄
        int(ps.SURVIVE_OBJECT_SUBTYPE_KNUCKLES_L),  # 左手 Knuckles
        int(ps.SURVIVE_OBJECT_SUBTYPE_KNUCKLES_R),  # 右手 Knuckles
    }


def _object_buttons(raw_object: Any) -> dict[str, Any]:
    # 读取控制器类对象的各种按钮/轴状态，组装为字典
    ps = pysurvive  # 取 pysurvive 模块
    if ps is None or not _object_is_controller_like(raw_object):  # 模块缺失或非控制器
        return {}  # 返回空字典

    button_mask = _simple_button_mask(raw_object)  # 读取按钮掩码
    touch_mask = _simple_touch_mask(raw_object)  # 读取触摸掩码

    buttons: dict[str, Any] = {  # 组装按钮状态字典
        "trigger": _simple_axis(raw_object, int(ps.SURVIVE_AXIS_TRIGGER)),  # 扳机轴
        "trackpad_x": _simple_axis(raw_object, int(ps.SURVIVE_AXIS_TRACKPAD_X)),  # 触控板 X
        "trackpad_y": _simple_axis(raw_object, int(ps.SURVIVE_AXIS_TRACKPAD_Y)),  # 触控板 Y
        "trackpad_pressed": _mask_has(button_mask, int(ps.SURVIVE_BUTTON_TRACKPAD)),  # 触控板按下
        "trackpad_touched": _mask_has(touch_mask, int(ps.SURVIVE_BUTTON_TRACKPAD)),  # 触控板触摸
        "grip_button": _mask_has(button_mask, int(ps.SURVIVE_BUTTON_GRIP)),  # 握持按钮
        "menu_button": _mask_has(button_mask, int(ps.SURVIVE_BUTTON_MENU)),  # 菜单按钮
    }

    thumbstick_x = _simple_axis(raw_object, int(ps.SURVIVE_AXIS_JOYSTICK_X))  # 摇杆 X
    thumbstick_y = _simple_axis(raw_object, int(ps.SURVIVE_AXIS_JOYSTICK_Y))  # 摇杆 Y
    if thumbstick_x is not None:  # 存在摇杆 X
        buttons["thumbstick_x"] = thumbstick_x  # 加入摇杆 X
        buttons["thumbstick_pressed"] = _mask_has(button_mask, int(ps.SURVIVE_BUTTON_THUMBSTICK))  # 摇杆按下
        buttons["thumbstick_touched"] = _mask_has(touch_mask, int(ps.SURVIVE_BUTTON_THUMBSTICK))  # 摇杆触摸
    if thumbstick_y is not None:  # 存在摇杆 Y
        buttons["thumbstick_y"] = thumbstick_y  # 加入摇杆 Y
        buttons.setdefault(  # 若尚未设置则补入摇杆按下
            "thumbstick_pressed",
            _mask_has(button_mask, int(ps.SURVIVE_BUTTON_THUMBSTICK)),
        )
        buttons.setdefault(  # 若尚未设置则补入摇杆触摸
            "thumbstick_touched",
            _mask_has(touch_mask, int(ps.SURVIVE_BUTTON_THUMBSTICK)),
        )

    return {key: value for key, value in buttons.items() if value is not None}  # 过滤掉值为 None 的项


class survive_device:
    """Wrapper that matches the pose/button API expected by the teleop code."""
    # 中文释义：封装器，提供遥操作代码期望的位姿/按钮 API。

    def __init__(self, ctx: "survive_context", object_name: str, raw_object: Any):
        # 初始化：保存上下文、对象名与原始对象，并准备状态锁
        self.ctx = ctx  # 所属上下文
        self.object_name = object_name  # 设备对象名
        self.raw_object = raw_object  # 底层 pysurvive 原始对象
        self._pose: tuple[tuple[float, float, float], tuple[float, float, float, float]] | None = None  # 缓存位姿
        self._state_lock = threading.Lock()  # 保护状态的线程锁

    def update_raw_object(self, raw_object: Any) -> None:
        # 更新底层原始对象（加锁）
        with self._state_lock:  # 加锁
            self.raw_object = raw_object  # 更新原始对象

    def update_pose(
        self,
        pose: tuple[tuple[float, float, float], tuple[float, float, float, float]],
    ) -> None:
        # 更新缓存位姿（加锁）
        with self._state_lock:  # 加锁
            self._pose = pose  # 更新位姿

    def get_pose_quaternion(self):
        # 返回 [x,y,z,qw,qx,qy,qz] 形式的位姿
        with self._state_lock:  # 加锁读取
            pose = self._pose  # 取出缓存位姿
        if pose is None:  # 无位姿
            return None  # 返回 None
        pos, quat = pose  # 解包位置与四元数
        return [pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3]]  # 拼为 7 元素列表

    def get_serial(self) -> str:
        # 返回设备序列号（此处为对象名）
        return self.object_name  # 返回对象名

    def get_controller_inputs(self) -> dict[str, Any]:
        # 读取当前按钮状态
        with self._state_lock:  # 加锁读取
            raw_object = self.raw_object  # 取出原始对象
        return _object_buttons(raw_object)  # 解析按钮状态并返回

    def trigger_haptic_pulse(self, duration_micros: int = 1000, axis_id: int = 0) -> None:
        # 触觉脉冲接口（当前实现为空，删除参数避免未使用告警）
        del duration_micros, axis_id  # 丢弃未使用参数


class survive_context:
    """Minimal registry backed by pysurvive.SimpleContext."""
    # 中文释义：由 pysurvive.SimpleContext 支持的最小设备注册表。

    def __init__(
        self,
        args: Sequence[str] | None = None,
        discovery_timeout_sec: float = 3.0,
    ):
        # 初始化：创建 pysurvive 上下文并启动后台轮询线程
        ps = _require_pysurvive()  # 确保 pysurvive 可用
        argv = list(args) if args is not None else [  # 构造传给 SimpleContext 的参数列表
            "vive_publisher",  # 程序名
            "--no-stdin",  # 禁用标准输入
            "--quiet",  # 静默模式
        ]

        self.ctx = ps.SimpleContext(argv)  # 创建 pysurvive 简单上下文
        self.devices: dict[str, survive_device] = {}  # 已发现设备字典
        self._backend = "simple"  # 后端标识
        self._device_lock = threading.Lock()  # 设备字典锁
        self._closed = threading.Event()  # 关闭事件

        self._poll_thread = threading.Thread(  # 创建后台轮询线程
            target=self._poll_loop,  # 线程入口函数
            name="pysurvive-poll",  # 线程名
            daemon=True,  # 守护线程
        )
        self._poll_thread.start()  # 启动轮询线程
        self._wait_for_devices(float(discovery_timeout_sec))  # 等待设备发现

    def _iter_raw_objects(self) -> list[Any]:
        # 返回当前所有原始对象的列表
        try:  # 尝试调用 Objects()
            return list(self.ctx.Objects())  # 转为列表返回
        except Exception:  # 失败
            return []  # 返回空列表

    def _register_object(self, raw_object: Any) -> survive_device | None:
        # 注册单个原始对象，返回对应设备封装
        object_name = _object_name(raw_object)  # 读取对象名
        if object_name is None:  # 无名称
            return None  # 返回 None

        with self._device_lock:  # 加锁
            dev = self.devices.get(object_name)  # 查找已有设备
            if dev is None:  # 不存在
                dev = survive_device(self, object_name, raw_object)  # 新建设备封装
                self.devices[object_name] = dev  # 注册到字典
            else:  # 已存在
                dev.update_raw_object(raw_object)  # 更新原始对象
        return dev  # 返回设备封装

    def _sync_object(self, raw_object: Any) -> None:
        # 同步单个对象：注册并更新其位姿
        dev = self._register_object(raw_object)  # 注册对象
        if dev is None:  # 注册失败
            return  # 返回
        pose = _object_pose(raw_object)  # 读取位姿
        if pose is not None:  # 有有效位姿
            dev.update_pose(pose)  # 更新设备位姿

    def _sync_objects(self) -> None:
        # 同步所有原始对象
        for raw_object in self._iter_raw_objects():  # 遍历原始对象
            self._sync_object(raw_object)  # 逐个同步

    def _next_updated(self) -> Any:
        # 获取下一个已更新的对象
        try:  # 尝试调用 NextUpdated()
            return self.ctx.NextUpdated()  # 返回已更新对象
        except Exception:  # 失败
            return None  # 返回 None

    def _poll_loop(self) -> None:
        # 后台轮询循环：持续读取更新并同步
        while not self._closed.is_set():  # 未关闭时循环
            updated = self._next_updated()  # 获取下一个更新对象
            if updated is None:  # 无更新对象
                self._sync_objects()  # 全量同步一次
                try:  # 尝试检查上下文是否仍在运行
                    if not bool(self.ctx.Running()):  # 已停止运行
                        break  # 退出循环
                except Exception:  # 忽略异常
                    pass
                time.sleep(0.01)  # 短暂休眠
                continue  # 继续循环
            self._sync_object(updated)  # 同步该更新对象

    def _wait_for_devices(self, timeout_sec: float) -> None:
        # 在超时时间内等待至少发现一个设备
        deadline = time.time() + max(timeout_sec, 0.0)  # 计算截止时间
        while time.time() < deadline:  # 未到截止时间
            self._sync_objects()  # 同步对象
            if self.devices:  # 已发现设备
                return  # 返回
            time.sleep(0.02)  # 短暂休眠
        self._sync_objects()  # 最后一次同步

    def close(self) -> None:
        # 关闭上下文：停止轮询线程并释放底层资源
        self._closed.set()  # 置关闭事件
        if self._poll_thread.is_alive():  # 轮询线程存活
            self._poll_thread.join(timeout=0.5)  # 等待线程退出（最多 0.5 秒）

        ps = pysurvive  # 取 pysurvive 模块
        ptr = getattr(self.ctx, "ptr", None)  # 取底层上下文指针
        close_fn = None if ps is None else getattr(ps, "survive_simple_close", None)  # 取关闭函数
        if ptr is not None and callable(close_fn):  # 指针与关闭函数均可用
            try:  # 尝试调用关闭
                close_fn(ptr)  # 关闭底层上下文
            except Exception:  # 忽略异常
                pass
