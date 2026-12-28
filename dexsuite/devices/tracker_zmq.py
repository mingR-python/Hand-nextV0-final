from __future__ import annotations  # 启用延迟注解求值

import json  # JSON 解析/序列化，用于收发消息
import math  # 数学函数，用于角度转角度制
import threading  # 线程模块，用于后台接收线程与锁
import time  # 时间模块，用于时间戳与超时
from typing import Any  # 引入 Any 类型标注

import numpy as np  # 数值计算库，用于构造位姿矩阵

from .triad_utils import TriadLocalPose as tlp  # 导入 TriadLocalPose 作为 tlp，用于四元数/欧拉角转换

try:  # 尝试导入 pyzmq
    import zmq  # type: ignore
except Exception as _e:  # pragma: no cover
    # 导入失败置 None 并记录错误
    zmq = None  # type: ignore[assignment]
    _ZMQ_IMPORT_ERROR: Exception | None = _e  # 保存导入错误
else:  # pragma: no cover
    # 导入成功清空错误
    _ZMQ_IMPORT_ERROR = None


def _require_zmq():
    # 确保 zmq 可用，否则抛错
    if zmq is None:  # pragma: no cover
        raise RuntimeError(  # 未安装则抛错
            "Tracker ZMQ transport requires 'pyzmq' (pip install pyzmq).",
        ) from _ZMQ_IMPORT_ERROR
    return zmq  # 返回 zmq 模块


def _coerce_pose(payload: Any) -> list[float] | None:
    # 校验并转换位姿载荷为长度 7 的浮点列表
    if not isinstance(payload, (list, tuple)) or len(payload) < 7:  # 非列表/元组或长度不足 7
        return None  # 返回 None
    try:  # 尝试转换前 7 项
        return [float(v) for v in payload[:7]]  # 返回浮点列表
    except (TypeError, ValueError):  # 转换失败
        return None  # 返回 None


def _coerce_buttons(payload: Any) -> dict[str, Any]:
    # 校验并转换按钮载荷为字典
    if not isinstance(payload, dict):  # 非字典
        return {}  # 返回空字典
    coerced: dict[str, Any] = {}  # 结果字典
    for key, value in payload.items():  # 遍历键值
        normalized = _coerce_json_value(value)  # 递归规范化值
        if normalized is None:  # 值无法规范化
            continue  # 跳过
        coerced[str(key)] = normalized  # 存入结果
    return coerced  # 返回字典


def _coerce_json_value(value: Any) -> Any:
    # 递归把 JSON 值规范化为可序列化的基本类型
    if value is None or isinstance(value, (bool, int, float, str)):  # 已是基本类型
        return value  # 直接返回
    if isinstance(value, bytes):  # 字节类型
        return value.decode("utf-8", errors="ignore")  # 解码为字符串
    if hasattr(value, "item") and callable(value.item):  # 形如 numpy 标量（有 .item()）
        try:  # 尝试调用 item() 后递归
            return _coerce_json_value(value.item())  # 递归规范化标量
        except Exception:  # 失败
            return str(value)  # 退化为字符串
    if isinstance(value, (list, tuple)):  # 列表/元组
        return [_coerce_json_value(item) for item in value]  # 递归处理每个元素
    try:  # 尝试转 float
        return float(value)  # 返回浮点
    except (TypeError, ValueError):  # 失败
        return str(value)  # 退化为字符串


class tracker_zmq_device:
    """Tracked device backed by the latest ZMQ sample."""
    # 中文释义：由最新 ZMQ 样本驱动的被追踪设备。

    def __init__(
        self,
        ctx: "tracker_zmq_context",
        object_name: str,
        stale_timeout_sec: float,
    ):
        # 初始化：保存上下文、对象名与过期超时，并准备锁
        self.ctx = ctx  # 所属上下文
        self.object_name = object_name  # 设备对象名
        self._pose: list[float] | None = None  # 缓存位姿
        self._buttons: dict[str, Any] = {}  # 缓存按钮状态
        self._last_update_t = 0.0  # 上次更新时间
        self._stale_timeout_sec = float(stale_timeout_sec)  # 过期超时（秒）
        self._pose_lock = threading.Lock()  # 位姿保护锁

    def _latest_pose(self) -> tuple[list[float] | None, float | None, bool]:
        # 返回最新位姿、年龄与是否新鲜
        with self._pose_lock:  # 加锁读取
            pose = None if self._pose is None else list(self._pose)  # 拷贝位姿列表
            last_update_t = self._last_update_t  # 取更新时间
        if pose is None:  # 无位姿
            return None, None, False  # 返回 None,None,False
        age_sec = time.time() - last_update_t  # 计算数据年龄（秒）
        return pose, age_sec, age_sec <= self._stale_timeout_sec  # 返回位姿、年龄与新鲜标志

    def update_state(
        self,
        pose: list[float] | None,
        buttons: dict[str, Any],
        sample_time: float,
    ) -> None:
        # 更新设备状态（位姿、按钮与采样时间）
        with self._pose_lock:  # 加锁
            if pose is not None:  # 有位姿
                self._pose = list(pose)  # 拷贝并保存
            self._buttons = dict(buttons)  # 拷贝并保存按钮
            self._last_update_t = float(sample_time)  # 记录采样时间

    def get_pose_quaternion(self):
        # 返回 [x,y,z,qw,qx,qy,qz] 位姿（过期返回 None）
        pose, _age_sec, fresh = self._latest_pose()  # 获取最新位姿与新鲜标志
        if pose is None or not fresh:  # 无位姿或已过期
            return None  # 返回 None
        return pose  # 返回位姿

    def get_pose_matrix(self):
        # 返回 3x4 位姿矩阵
        pose = self.get_pose_quaternion()  # 获取四元数位姿
        if pose is None:  # 无位姿
            return None  # 返回 None
        x, y, z, qw, qx, qy, qz = pose[:7]  # 解包位置与四元数
        R = tlp.R_from_quat_wxyz(qw, qx, qy, qz)  # 四元数转旋转矩阵
        M = np.zeros((3, 4), dtype=float)  # 创建 3x4 零矩阵
        M[:, :3] = R  # 前 3 列填旋转矩阵
        M[:, 3] = [x, y, z]  # 第 4 列填平移
        return M  # 返回矩阵

    def get_pose_euler(self):
        # 返回 [x,y,z,yaw,pitch,roll]（角度制）
        pose = self.get_pose_quaternion()  # 获取四元数位姿
        if pose is None:  # 无位姿
            return None  # 返回 None
        x, y, z, qw, qx, qy, qz = pose[:7]  # 解包位置与四元数
        R = tlp.R_from_quat_wxyz(qw, qx, qy, qz)  # 四元数转旋转矩阵
        roll, pitch, yaw = tlp.euler_rpy_from_R_zyx(R)  # 提取 roll/pitch/yaw（弧度）
        return [  # 返回位置 + 角度制姿态
            x,  # x
            y,  # y
            z,  # z
            math.degrees(yaw),  # yaw 转角度
            math.degrees(pitch),  # pitch 转角度
            math.degrees(roll),  # roll 转角度
        ]

    def pose_status(self) -> dict[str, Any]:
        # 返回位姿可读性状态字典
        pose, age_sec, fresh = self._latest_pose()  # 获取最新位姿与新鲜标志
        raw_quat = pose is not None  # 是否有原始位姿
        status: dict[str, Any] = {  # 组装状态字典
            "age_sec": age_sec,  # 数据年龄
            "fresh": bool(raw_quat and fresh),  # 是否新鲜
        }
        for key in ("quat", "euler", "matrix"):  # 遍历三种表示
            status[f"raw_{key}"] = raw_quat  # 原始可用性
            status[f"readable_{key}"] = bool(raw_quat and fresh)  # 可读可用性
        return status  # 返回状态字典

    def get_serial(self) -> str:
        # 返回设备序列号（对象名）
        return self.object_name  # 返回对象名

    def get_controller_inputs(self) -> dict[str, Any]:
        # 返回当前按钮状态
        with self._pose_lock:  # 加锁读取
            return dict(self._buttons)  # 返回按钮副本

    def trigger_haptic_pulse(self, duration_micros: int = 1000, axis_id: int = 0) -> None:
        # 触觉脉冲接口（空实现）
        del duration_micros, axis_id  # 丢弃未使用参数


class tracker_zmq_context:
    """Subscriber-side registry that mirrors tracked devices from a PUB socket."""
    # 中文释义：订阅端注册表，从 PUB 套接字镜像被追踪设备。

    def __init__(
        self,
        endpoint: str = "tcp://127.0.0.1:5557",
        topic: str = "lighthouse.poses",
        discovery_timeout_sec: float = 3.0,
        recv_timeout_ms: int = 100,
        stale_timeout_sec: float = 0.5,
    ):
        # 初始化订阅上下文并启动接收线程
        zq = _require_zmq()  # 确保 zmq 可用
        self.endpoint = endpoint  # 订阅地址
        self.topic = str(topic)  # 订阅主题
        self.devices: dict[str, tracker_zmq_device] = {}  # 设备字典

        self._device_lock = threading.Lock()  # 设备字典锁
        self._closed = threading.Event()  # 关闭事件
        self._recv_timeout_ms = int(recv_timeout_ms)  # 接收超时（毫秒）
        self._stale_timeout_sec = float(stale_timeout_sec)  # 数据过期超时（秒）

        self._ctx = zq.Context.instance()  # 获取共享 ZMQ 上下文
        self._socket = self._ctx.socket(zq.SUB)  # 创建 SUB 套接字
        self._socket.setsockopt(zq.LINGER, 0)  # 关闭时不阻塞（LINGER=0）
        self._socket.setsockopt(zq.RCVHWM, 1)  # 接收高水位 1（只留最新）
        self._socket.setsockopt(zq.SUBSCRIBE, self.topic.encode("utf-8"))  # 订阅主题
        self._socket.connect(self.endpoint)  # 连接发布端

        self._recv_thread = threading.Thread(  # 创建接收线程
            target=self._recv_loop,  # 线程入口
            name="tracker-zmq-sub",  # 线程名
            daemon=True,  # 守护线程
        )
        self._recv_thread.start()  # 启动接收线程
        self._wait_for_devices(float(discovery_timeout_sec))  # 等待设备发现

    def _recv_loop(self) -> None:
        # 接收循环：轮询并解析消息
        zq = _require_zmq()  # 确保 zmq 可用
        poller = zq.Poller()  # 创建轮询器
        poller.register(self._socket, zq.POLLIN)  # 注册套接字的可读事件

        while not self._closed.is_set():  # 未关闭时循环
            try:  # 尝试轮询
                events = dict(poller.poll(self._recv_timeout_ms))  # 轮询并返回事件字典
            except Exception:  # 轮询异常
                if self._closed.is_set():  # 已关闭
                    break  # 退出
                continue  # 继续
            if self._socket not in events:  # 套接字无事件
                continue  # 继续

            try:  # 尝试接收多段消息
                topic, payload = self._socket.recv_multipart(flags=zq.NOBLOCK)  # 非阻塞接收主题与载荷
            except zq.Again:  # 无可用消息
                continue  # 继续
            except Exception:  # 其他异常
                if self._closed.is_set():  # 已关闭
                    break  # 退出
                continue  # 继续

            if topic.decode("utf-8", errors="ignore") != self.topic:  # 主题不匹配
                continue  # 跳过

            try:  # 尝试解析 JSON
                message = json.loads(payload.decode("utf-8"))  # 解析 JSON 消息
            except Exception:  # 解析失败
                continue  # 跳过

            self._apply_message(message)  # 应用消息更新设备状态

    def _apply_message(self, message: dict[str, Any]) -> None:
        # 应用一条消息中的设备状态
        receive_time = time.time()  # 记录接收时间
        devices = message.get("devices", {})  # 取出设备字典
        if not isinstance(devices, dict):  # 非字典
            return  # 返回

        with self._device_lock:  # 加锁
            for object_name, state in devices.items():  # 遍历每个设备
                if not isinstance(object_name, str) or not isinstance(state, dict):  # 名称或状态类型不符
                    continue  # 跳过
                pose = _coerce_pose(state.get("pose"))  # 转换位姿
                buttons = _coerce_buttons(state.get("buttons"))  # 转换按钮
                if pose is None and not buttons:  # 位姿与按钮均无效
                    continue  # 跳过

                dev = self.devices.get(object_name)  # 查找已有设备
                if dev is None:  # 不存在
                    dev = tracker_zmq_device(  # 新建设备封装
                        self,
                        object_name,
                        stale_timeout_sec=self._stale_timeout_sec,
                    )
                    self.devices[object_name] = dev  # 注册到字典
                dev.update_state(  # 更新设备状态
                    pose=pose,
                    buttons=buttons,
                    sample_time=receive_time,
                )

    def _wait_for_devices(self, timeout_sec: float) -> None:
        # 在超时时间内等待至少一个设备
        deadline = time.time() + max(timeout_sec, 0.0)  # 计算截止时间
        while time.time() < deadline:  # 未到截止时间
            with self._device_lock:  # 加锁检查
                if self.devices:  # 已有设备
                    return  # 返回
            time.sleep(0.02)  # 短暂休眠

    def close(self) -> None:
        # 关闭订阅上下文
        self._closed.set()  # 置关闭事件
        recv_thread = getattr(self, "_recv_thread", None)  # 取接收线程
        if recv_thread is not None and recv_thread.is_alive():  # 线程存活
            recv_thread.join(timeout=max(0.2, self._recv_timeout_ms / 1000.0 + 0.1))  # 等待退出
        try:  # 尝试关闭套接字
            self._socket.close(0)  # 立即关闭（LINGER=0）
        except Exception:  # 忽略异常
            pass


class tracker_zmq_publisher:
    """Publisher that broadcasts the latest pose snapshot for all tracked devices."""
    # 中文释义：广播所有被追踪设备最新位姿快照的发布器。

    def __init__(
        self,
        bind_endpoint: str = "tcp://*:5557",
        topic: str = "lighthouse.poses",
    ):
        # 初始化发布器
        zq = _require_zmq()  # 确保 zmq 可用
        self.topic = str(topic)  # 发布主题
        self._ctx = zq.Context.instance()  # 获取共享 ZMQ 上下文
        self._socket = self._ctx.socket(zq.PUB)  # 创建 PUB 套接字
        self._socket.setsockopt(zq.LINGER, 0)  # 关闭不阻塞
        self._socket.setsockopt(zq.SNDHWM, 1)  # 发送高水位 1
        self._socket.bind(bind_endpoint)  # 绑定发布地址
        self.last_device_formats: dict[str, tuple[str, ...]] = {}  # 各设备已发布格式记录

    def publish_snapshot(self, devices: dict[str, Any], published_at: float | None = None) -> int:
        # 发布一次设备快照，返回发送的设备数
        sent_at = time.time() if published_at is None else float(published_at)  # 采样/发送时间
        payload: dict[str, Any] = {"t": sent_at, "devices": {}}  # 初始化载荷
        device_formats: dict[str, tuple[str, ...]] = {}  # 设备格式记录

        for object_name, dev in sorted(devices.items()):  # 按名称排序遍历设备
            try:  # 尝试读取位姿
                pose = dev.get_pose_quaternion()  # 获取四元数位姿
            except Exception:  # 读取失败
                continue  # 跳过
            try:  # 尝试读取按钮
                buttons = dev.get_controller_inputs() or {}  # 获取按钮状态
            except Exception:  # 读取失败
                buttons = {}  # 置空
            pose = _coerce_pose(pose)  # 规范化位姿
            buttons = _coerce_buttons(buttons)  # 规范化按钮
            if pose is None and not buttons:  # 位姿与按钮均无效
                continue  # 跳过
            state: dict[str, Any] = {  # 组装设备状态
                "serial": getattr(dev, "get_serial", lambda: object_name)(),  # 序列号
                "t": sent_at,  # 时间戳
            }
            if pose is not None:  # 有位姿
                state["pose"] = pose  # 加入位姿
            if buttons:  # 有按钮
                state["buttons"] = buttons  # 加入按钮
            payload["devices"][str(object_name)] = state  # 写入载荷
            formats = []  # 记录格式
            if pose is not None:  # 含位姿
                formats.append("quat")  # 记录 quat 格式
            if buttons:  # 含按钮
                formats.append("buttons")  # 记录 buttons 格式
            device_formats[str(object_name)] = tuple(formats)  # 保存格式元组

        self._socket.send_multipart(  # 发送多段消息
            [
                self.topic.encode("utf-8"),  # 主题段
                json.dumps(payload, separators=(",", ":")).encode("utf-8"),  # 紧凑 JSON 载荷段
            ],
        )
        self.last_device_formats = device_formats  # 更新格式记录
        return len(payload["devices"])  # 返回设备数

    def close(self) -> None:
        # 关闭发布器
        try:  # 尝试关闭套接字
            self._socket.close(0)  # 立即关闭
        except Exception:  # 忽略异常
            pass
