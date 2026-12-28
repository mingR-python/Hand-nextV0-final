"""Vive controller device backends and ZMQ bridge helpers."""
# 中文释义：Vive 控制器设备后端与 ZMQ 桥接辅助。

from __future__ import annotations  # 启用延迟注解求值

import contextlib  # 上下文管理器工具，用于静默抑制异常
import time  # 时间模块，用于发现超时与周期控制
from collections.abc import Callable  # 导入可调用类型标注
from typing import Any  # 导入 Any 类型标注

import numpy as np  # 数值计算库

try:  # 尝试导入 openvr（SteamVR 的 Python 绑定）
    # 导入 openvr
    import openvr  # type: ignore
# 捕获导入异常并保留其原因
except Exception as _e:  # noqa: BLE001  # pragma: no cover
    # 导入失败时将 openvr 置为 None
    openvr = None  # type: ignore[assignment]
    _OPENVR_IMPORT_ERROR: Exception | None = _e  # 保存导入错误以便后续抛出
# 导入成功分支
else:  # pragma: no cover
    _OPENVR_IMPORT_ERROR = None  # 无导入错误

from .device import Device  # 导入设备基类
from .survive_utils import survive_context  # 导入 libsurvive 设备上下文
from .tracker_zmq import tracker_zmq_context, tracker_zmq_publisher  # 导入 ZMQ 追踪器上下文与发布器
from .triad_utils import (  # 从 triad 工具导入位姿辅助与 OpenVR 封装
    # 本地位姿辅助类，别名为 tlp
    TriadLocalPose as tlp,  # noqa: N813
    _require_openvr,  # 确保 openvr 可用的检查函数
    triad_openvr,  # OpenVR 设备封装类
)  # 导入结束

DEFAULT_ZMQ_ENDPOINT = "tcp://localhost:5558"  # 默认 ZMQ 读取端地址
DEFAULT_ZMQ_TOPIC = "lighthouse.poses"  # 默认 ZMQ 主题
DEFAULT_BRIDGE_ENDPOINT = "tcp://127.0.0.1:5558"  # 默认 ZMQ 桥接端地址
DEFAULT_BRIDGE_TOPIC = "vive.controller"  # 默认 ZMQ 桥接主题


# Vive 控制器基类：共享动作、标定、按键与状态逻辑
class BaseViveController(Device):
    """Shared Vive controller action, calibration, button, and status logic."""
    # 中文释义：共享 Vive 控制器动作、标定、按键与状态逻辑的基类。

    # 初始化控制器：选择传输后端、解析设备并完成标定
    def __init__(
        self,  # self 实例参数
        controller_id: str = "controller_1",  # 控制器名（默认 controller_1）
        side: str = "left",  # 控制器左右侧
        *,  # 以下为仅关键字参数
        source: str = "auto",  # 位姿来源：auto/quat/euler/matrix
        transport: str,  # 传输方式：openvr/survive/zmq
        endpoint: str | None = None,  # ZMQ 读取端地址
        topic: str | None = None,  # ZMQ 主题
        discovery_timeout_sec: float = 3.0,  # 设备发现超时（秒）
        recv_timeout_ms: int = 100,  # 接收超时（毫秒）
        stale_timeout_sec: float = 0.5,  # 数据陈旧超时（秒）
        gripper_callback: Callable[[int], None] | None = None,  # 夹爪回调函数
        haptics: bool = True,  # 是否启用触觉反馈
    ) -> None:  # 返回 None
        super().__init__(controller="OSCPose_abs_quat", normalized=False, gripper=True)  # 调用设备基类初始化（绝对四元数位姿、不归一化、启用夹爪）

        self.transport = self._normalize_transport(transport)  # 归一化传输方式
        self.discovery_timeout_sec = float(discovery_timeout_sec)  # 保存发现超时
        self.recv_timeout_ms = int(recv_timeout_ms)  # 保存接收超时
        self.stale_timeout_sec = float(stale_timeout_sec)  # 保存陈旧超时
        self.side = self._normalize_side(side)  # 归一化控制器侧
        self.controller_id = controller_id  # 保存控制器名
        self.source = self._normalize_source(source)  # 归一化位姿来源
        self.haptics = haptics  # 保存触觉开关
        self._gripper_cb = gripper_callback  # 保存夹爪回调
        self.endpoint = endpoint  # 保存 ZMQ 端点
        self.topic = topic  # 保存 ZMQ 主题

        self.vr, self.vrsystem = self._init_backend(  # 初始化传输后端，返回设备上下文与 VR 系统
            endpoint=endpoint,  # 传入端点
            topic=topic,  # 传入主题
            discovery_timeout_sec=discovery_timeout_sec,  # 传入发现超时
            recv_timeout_ms=recv_timeout_ms,  # 传入接收超时
            stale_timeout_sec=stale_timeout_sec,  # 传入陈旧超时
        )  # 初始化结束
        self.dev = self._resolve_controller(self.side, self.controller_id)  # 解析目标控制器设备
        self.name = self._device_name(self.dev)  # 保存设备名

        self.R0 = np.eye(3)  # 标定旋转原点（单位阵）
        self.p0 = np.zeros(3)  # 标定位置原点（零向量）
        self._has_cal = False  # 标记尚未标定

        self._grip_prev = False  # 上一帧握持键状态
        self._trigger_zone = 0  # 触发区间状态

        self.recalibrate()  # 执行初始标定

    @staticmethod  # 静态方法：归一化传输方式名称
    def _normalize_transport(transport: str) -> str:  # 定义传输方式归一化函数
        normalized = str(transport).strip().lower()  # 转小写并去空白
        if normalized in ("zmq_client", "remote", "bridge"):  # 若为旧别名
            return "zmq"  # 统一为 zmq
        return normalized  # 返回归一化结果

    @staticmethod  # 静态方法：归一化控制器侧
    def _normalize_side(side: str) -> str:  # 定义控制器侧归一化函数
        normalized = str(side).strip().lower()  # 转小写并去空白
        if normalized == "any":  # 若为任意侧
            return ""  # 置为空串
        return normalized  # 返回结果

    @staticmethod  # 静态方法：归一化位姿来源
    def _normalize_source(source: str) -> str:  # 定义位姿来源归一化函数
        normalized = str(source).strip().lower()  # 转小写并去空白
        if normalized == "auto":  # auto 原样返回
            return "auto"  # 返回 auto
        if normalized in ("quat", "quaternion"):  # 四元数别名
            return "quat"  # 统一为 quat
        if normalized in ("euler", "rpy"):  # 欧拉角别名
            return "euler"  # 统一为 euler
        if normalized == "matrix":  # 矩阵来源
            return "matrix"  # 返回 matrix
        raise ValueError("source must be 'auto', 'quat', 'euler', 'rpy', or 'matrix'.")  # 非法来源报错

    @staticmethod  # 静态方法：旧 ZMQ 来源别名的兼容入口
    def _normalize_zmq_source(source: str) -> str:  # 定义旧 ZMQ 来源兼容函数
        """Backward-compatible alias for the old ZMQ client helper."""  # 兼容旧 ZMQ 客户端辅助方法
        return BaseViveController._normalize_source(source)  # 转调通用归一化

    @staticmethod  # 静态方法：在两别名中解析出唯一取值
    def _resolve_alias(  # 在两别名中解析出唯一取值
        *,  # 以下为仅关键字参数
        value: str | None,  # 主值
        alias: str | None,  # 别名值
        default: str,  # 默认值
        value_name: str,  # 主值名
        alias_name: str,  # 别名名
    ) -> str:  # 返回最终字符串
        if value is not None and alias is not None and value != alias:  # 若两值都给出且不一致
            raise ValueError(  # 构造错误信息
                f"Received both {value_name}={value!r} and "  # 错误信息第一行
                f"{alias_name}={alias!r}; pass only one value.",  # 错误信息第二行
            )  # 结束 raise
        if value is not None:  # 若主值存在
            return value  # 返回主值
        if alias is not None:  # 若别名存在
            return alias  # 返回别名
        return default  # 返回默认值

    # -------------------- backend hooks --------------------

    def _init_backend(  # 后端初始化钩子（由子类实现）
        self,  # self 实例参数
        *,  # 仅关键字参数
        endpoint: str | None,  # 端点
        topic: str | None,  # 主题
        discovery_timeout_sec: float,  # 发现超时
        recv_timeout_ms: int,  # 接收超时
        stale_timeout_sec: float,  # 陈旧超时
    ) -> tuple[Any, Any | None]:  # 返回二元组
        del endpoint, topic, discovery_timeout_sec, recv_timeout_ms, stale_timeout_sec  # 基类不使用这些参数
        raise NotImplementedError  # 抛出未实现异常

    def _resolve_controller(self, side: str, fallback_id: str):  # 解析控制器钩子（由子类实现）
        del side, fallback_id  # 删除未使用参数
        raise NotImplementedError  # 抛出未实现异常

    # -------------------- device discovery helpers --------------------

    def _device_items(self) -> list[tuple[str, Any]]:  # 线程安全地列出设备项
        device_lock = getattr(self.vr, "_device_lock", None)  # 取设备锁（若有）
        if device_lock is None:  # 若没有锁
            return list(self.vr.devices.items())  # 直接返回设备项列表
        with device_lock:  # 加锁
            return list(self.vr.devices.items())  # 返回设备项副本

    @staticmethod  # 静态方法：取设备序列号
    def _device_serial(dev, fallback: str) -> str:  # 设备对象与回退名
        return str(getattr(dev, "get_serial", lambda: fallback)())  # 优先调用 get_serial，否则用回退名

    def _device_name(self, dev) -> str:  # 返回设备的传输相关名称
        """Return the transport-specific object name for the controller."""
        # 中文释义：返回该控制器在所选传输中的对象名。
        for name, registered_dev in self._device_items():  # 遍历已注册设备
            if registered_dev is dev:  # 若为同一设备对象
                return name  # 返回其注册名
        return self._device_serial(dev, "controller")  # 找不到则用序列号

    def _device_matches_side(self, name: str, dev, side: str) -> bool:  # 判断设备名是否匹配指定侧
        if not side:  # 无侧别要求
            return True  # 视为匹配
        serial = self._device_serial(dev, name)  # 取设备序列号
        haystacks = (name.lower(), serial.lower())  # 名字与序列号的小写形式
        return any(side in haystack for haystack in haystacks)  # 任一包含侧别关键字则匹配

    def _iter_controller_candidates(  # 遍历控制器候选设备
        self,  # self 实例参数
        device_items: list[tuple[str, Any]] | None = None,  # 设备项列表参数
    ) -> list[tuple[str, Any]]:  # 返回候选列表
        if device_items is None:  # 若未传入设备项
            device_items = self._device_items()  # 自行获取

        primary: list[tuple[str, Any]] = []  # 主候选列表
        secondary: list[tuple[str, Any]] = []  # 次候选列表
        for name, dev in sorted(device_items):  # 按名字排序遍历
            label = name.lower()  # 名字转小写
            if any(  # 若名字含头显/基站/追踪器关键词
                token in label  # 关键词元组开始
                for token in ("hmd", "lighthouse", "base", "tracker")  # 关键词
            ):  # 关键词元组结束
                continue  # 跳过这类设备
            if label.startswith(("lh0", "lh1", "lh2", "lhb", "tr")):  # 若名字以基站或追踪器前缀开头
                continue  # 也跳过

            if "controller" in label or label in ("left", "right"):  # 若名字含 controller 或直接为 left/right
                primary.append((name, dev))  # 加入主候选
                continue  # 继续下一项

            buttons = {}  # 按键字典初值
            with contextlib.suppress(Exception):  # 静默忽略读取异常
                buttons = dev.get_controller_inputs() or {}  # 读取控制器输入
            if buttons:  # 若有按键数据
                primary.append((name, dev))  # 加入主候选
                continue  # 继续下一项

            if label.startswith(("wm", "ww", "lhr")) or "watchman" in label:  # 若为 watchman 等控制器别名
                secondary.append((name, dev))  # 加入次候选
        return primary + secondary  # 返回主候选在前、次候选在后

    def _openvr_controller_role(self, dev) -> str | None:  # 查询设备在 OpenVR 中的左右手角色
        if openvr is None:  # 若无 openvr
            return None  # 返回 None
        with contextlib.suppress(Exception):  # 静默忽略异常
            role = self.vrsystem.getControllerRoleForTrackedDeviceIndex(dev.index)  # 按设备索引查询控制器角色
            if role == openvr.TrackedControllerRole_LeftHand:  # 若为左手
                return "left"  # 返回 left
            if role == openvr.TrackedControllerRole_RightHand:  # 若为右手
                return "right"  # 返回 right
        return None  # 返回 None

    def _resolve_exact_device(  # 在设备项中精确解析出目标设备
        self,  # self 实例参数
        requested: str,  # 请求名
        requested_lower: str,  # 请求名小写
        device_items: list[tuple[str, Any]],  # 设备项列表
    ):  # 返回设备或 None
        devices = dict(device_items)  # 转为名字->设备字典
        if requested in devices:  # 若名字精确匹配
            return devices[requested]  # 返回该设备

        for name, dev in device_items:  # 遍历设备项
            serial = self._device_serial(dev, name)  # 取序列号
            if name.lower() == requested_lower or serial.lower() == requested_lower:  # 名字或序列号匹配请求名
                return dev  # 返回该设备
        return None  # 未找到返回 None

    def _resolve_candidate_device(  # 按侧别/编号/名称解析候选设备
        self,  # self 实例参数
        requested_lower: str,  # 请求名小写
        side: str,  # 侧别
        controller_candidates: list[tuple[str, Any]],  # 控制器候选列表
    ):  # 函数签名结束
        if side:  # 若指定了侧别
            for name, dev in controller_candidates:  # 遍历候选
                if self._device_matches_side(name, dev, side):  # 若设备匹配该侧
                    return dev  # 返回该设备

        if requested_lower.startswith("controller_"):  # 若请求名形如 controller_N
            suffix = requested_lower.rsplit("_", maxsplit=1)[-1]  # 取最后一段序号
            if suffix.isdigit():  # 若为数字
                idx = int(suffix) - 1  # 转为从 0 开始的索引
                if 0 <= idx < len(controller_candidates):  # 若索引在范围内
                    return controller_candidates[idx][1]  # 按序号返回候选

        for name, dev in controller_candidates:  # 遍历候选设备
            serial = self._device_serial(dev, name)  # 取序列号
            haystacks = (name.lower(), serial.lower())  # 名字与序列号的小写
            if any(requested_lower and requested_lower in haystack for haystack in haystacks):  # 若请求名出现在其中
                return dev  # 返回该设备

        if controller_candidates:  # 若存在候选
            return controller_candidates[0][1]  # 返回第一个候选
        return None  # 否则返回 None

    def _resolve_registry_controller(self, side: str, fallback_id: str):  # 在发现超时内轮询查找控制器
        requested = (fallback_id or "").strip()  # 请求名（去空白）
        requested_lower = requested.lower()  # 请求名小写
        deadline = time.time() + max(self.discovery_timeout_sec, 0.0)  # 发现截止时间
        last_device_names: list[str] = []  # 最近一次设备名列表

        while True:  # 循环直到找到或超时
            device_items = self._device_items()  # 取设备项
            last_device_names = sorted(name for name, _ in device_items)  # 记录设备名

            dev = self._resolve_exact_device(  # 先尝试精确匹配
                requested,  # 请求名
                requested_lower,  # 请求名小写
                device_items,  # 设备项
            )  # 精确匹配结束
            if dev is not None:  # 若找到
                return dev, last_device_names  # 返回设备与设备名

            controller_candidates = self._iter_controller_candidates(device_items)  # 获取控制器候选
            dev = self._resolve_candidate_device(  # 再按候选规则匹配
                requested_lower,  # 请求名小写
                side,  # 侧别
                controller_candidates,  # 候选列表
            )  # 匹配结束
            if dev is not None:  # 若找到
                return dev, last_device_names  # 返回设备与设备名

            if time.time() >= deadline:  # 若已超时
                break  # 跳出循环
            time.sleep(0.05)  # 短暂睡眠后重试

        return None, last_device_names  # 返回未找到与设备名

    # -------------------- calibration/status --------------------

    def recalibrate(self) -> None:  # 重置标定原点
        """Resets the (R0, p0) calibration origin."""
        # 中文释义：重置 (R0, p0) 标定原点。
        deadline = time.time() + 1.0  # 标定截止时间（1 秒）
        rw_pw: tuple[np.ndarray, np.ndarray] | None = None  # 位姿缓存
        while rw_pw is None and time.time() < deadline:  # 在截止前轮询位姿
            rw_pw = tlp.read_pose(self.dev, self.source)  # 读取位姿
            if rw_pw is None:  # 若尚未读到
                time.sleep(0.002)  # 短暂睡眠
        if rw_pw is None:  # 若超时仍未读到
            return  # 放弃标定

        rw, pw = rw_pw  # 解包旋转与位置
        rw = tlp.orthonormalize(rw)  # 正交化旋转

        self.R0 = rw.copy()  # 保存旋转原点
        self.p0 = pw.copy()  # 保存位置原点
        self._has_cal = True  # 标记已标定

        print(f"\n[CONTROLLER] {self.name} {self.side} recalibrated.", flush=True)  # 打印标定完成信息
        if self.haptics:  # 若启用触觉
            with contextlib.suppress(Exception):  # 静默忽略异常
                self.dev.trigger_haptic_pulse(duration_micros=900, axis_id=0)  # 触发一次触觉脉冲

    def _source_key(self) -> str:  # 返回用于状态查询的来源键
        if self.source in ("auto", "quat"):  # auto/quat 统一为 quat
            return "quat"  # 返回 quat
        return self.source  # 返回来源名

    def _read_source_sample(self):  # 按来源读取一帧原始位姿
        if self.source == "matrix":  # 矩阵来源
            return self.dev.get_pose_matrix()  # 读取位姿矩阵
        if self.source == "euler":  # 欧拉来源
            return self.dev.get_pose_euler()  # 读取欧拉角
        return self.dev.get_pose_quaternion()  # 默认读取四元数

    def pose_source_available(self) -> bool:  # 判断所选来源当前是否有样本
        """Return whether the selected pose source currently has a sample."""
        # 中文释义：返回所选位姿来源当前是否有样本。
        with contextlib.suppress(Exception):  # 静默忽略异常
            return self._read_source_sample() is not None  # 若读到样本则返回 True
        return False  # 异常或无样本返回 False

    @property  # 属性：是否已标定
    def calibrated(self) -> bool:  # 返回是否已捕获标定原点的属性
        """Return whether a calibration origin has been captured."""
        # 中文释义：返回是否已捕获标定原点。
        return self._has_cal  # 返回标定标志

    def _device_status(self, name: str, dev) -> dict[str, Any]:  # 构造单台设备的诊断信息
        serial = name  # 序列号初值取名字
        with contextlib.suppress(Exception):  # 静默忽略异常
            serial = self._device_serial(dev, name)  # 读取序列号
        status: dict[str, Any] = {  # 构造状态字典
            "name": name,  # 设备名
            "serial": str(serial),  # 序列号
            "selected": dev is self.dev,  # 是否为当前选中设备
        }  # 字典结束
        pose_status = getattr(dev, "pose_status", None)  # 取设备的 pose_status 方法
        if callable(pose_status):  # 若可调用
            with contextlib.suppress(Exception):  # 静默忽略异常
                status.update(pose_status())  # 合并设备自带状态
                return status  # 返回状态

        for key, method_name in (  # 遍历三种位姿表示
            ("quat", "get_pose_quaternion"),  # 四元数
            ("euler", "get_pose_euler"),  # 欧拉角
            ("matrix", "get_pose_matrix"),  # 矩阵
        ):  # 元组结束
            sample = None  # 样本初值 None
            with contextlib.suppress(Exception):  # 静默忽略异常
                sample = getattr(dev, method_name)()  # 调用对应读取方法
            status[f"readable_{key}"] = sample is not None  # 记录是否可读
            status[f"raw_{key}"] = sample is not None  # 记录是否有原始数据
        status["fresh"] = any(  # 若任一表示可读则视为新鲜
            bool(status.get(f"readable_{key}"))  # 遍历表示
            for key in ("quat", "euler", "matrix")  # 条件
        )  # 判断结束
        status["age_sec"] = None  # 状态年龄未知
        return status  # 返回状态

    def bridge_status(self) -> dict[str, Any]:  # 返回当前传输的诊断信息
        """Return diagnostic information for the active controller transport."""
        # 中文释义：返回当前控制器传输的诊断信息字典。
        devices = [self._device_status(name, dev) for name, dev in self._device_items()]  # 收集全部设备状态
        selected = next((device for device in devices if device.get("selected")), None)  # 找出选中设备
        source_key = self._source_key()  # 来源键
        return {  # 构造状态字典
            "transport": self.transport,  # 传输方式
            "endpoint": self.endpoint,  # 端点
            "topic": self.topic,  # 主题
            "side": self.side,  # 侧别
            "controller_id": self.controller_id,  # 控制器名
            "selected_device": self.name,  # 选中设备名
            "source": self.source,  # 位姿来源
            "source_key": source_key,  # 来源键
            "calibrated": self._has_cal,  # 是否已标定
            "source_available": bool(  # 所选来源是否可用
                selected and selected.get(f"readable_{source_key}"),  # 选中设备且其来源可读
            ),  # 可用性判断结束
            "devices": devices,  # 设备状态列表
        }  # 字典结束

    def bridge_status_text(self) -> str:  # 生成人类可读的桥接状态字符串
        """Return a compact human-readable bridge status string."""
        # 中文释义：返回紧凑的人类可读桥接状态字符串。
        status = self.bridge_status()  # 取状态字典
        device_parts = []  # 设备描述片段列表
        for device in status["devices"]:  # 遍历设备状态
            raw = ",".join(  # 拼接可读的原始表示
                key  # 键名
                for key in ("quat", "euler", "matrix")  # 遍历三种位姿表示
                if device.get(f"raw_{key}")  # 若该表示有原始数据
            )  # 拼接结束
            readable = ",".join(  # 拼接可读表示
                key  # 键名
                for key in ("quat", "euler", "matrix")  # 遍历三种位姿表示
                if device.get(f"readable_{key}")  # 若该表示可读
            )  # 拼接结束
            age_sec = device.get("age_sec")  # 取状态年龄
            age = "unknown" if age_sec is None else f"{float(age_sec):.3f}s"  # 格式化年龄（未知则 unknown）
            selected = "*" if device.get("selected") else ""  # 选中标记
            device_parts.append(  # 追加设备描述
                f"{selected}{device['name']}(age={age}, "  # 设备描述第一段
                f"raw={raw or 'none'}, readable={readable or 'none'})",  # 设备描述第二段
            )  # 追加结束
        devices = "; ".join(device_parts) or "none"  # 片段拼接，空则 none
        return (  # 拼接完整状态字符串
            f"transport={status['transport']} endpoint={status['endpoint']} "  # 传输与端点
            f"topic={status['topic']} selected={status['selected_device']} "  # 主题与选中设备
            f"source={status['source']} calibrated={status['calibrated']} "  # 来源与标定
            f"source_available={status['source_available']} devices=[{devices}]"  # 可用性与设备
        )  # 字符串结束

    # -------------------- inputs -> actions --------------------

    def _parse_actions(self, buttons: dict[str, Any] | None) -> list[int]:  # 把按键状态解析为夹爪动作
        if not buttons:  # 若无按键数据
            return [0]  # 返回中性动作

        grip_pressed = bool(buttons.get("grip_button", False) or buttons.get("grip", False))  # 握持键是否按下
        if (not self._grip_prev) and grip_pressed:  # 握持键由未按下变为按下时
            self.recalibrate()  # 重新标定
        self._grip_prev = grip_pressed  # 更新上一帧握持状态

        trig = float(buttons.get("trigger", 0.0))  # 读取扳机值
        new_zone = 1 if trig > 0.90 else (-1 if trig < 0.10 else 0)  # 按阈值划分为 -1/0/1 区间

        action = 0  # 默认动作 0
        if new_zone != self._trigger_zone:  # 若区间发生变化
            self._trigger_zone = new_zone  # 更新区间
            if new_zone in (-1, 1):  # 若进入两端区间
                action = new_zone  # 动作取该区间值
                if self._gripper_cb is not None:  # 若有夹爪回调
                    with contextlib.suppress(Exception):  # 静默忽略异常
                        self._gripper_cb(action)  # 调用回调
                if self.haptics:  # 若启用触觉
                    with contextlib.suppress(Exception):  # 静默忽略异常
                        self.dev.trigger_haptic_pulse(duration_micros=600, axis_id=0)  # 触发触觉反馈
        return [action]  # 返回夹爪动作列表

    def _current_buttons(self) -> dict[str, Any]:  # 读取当前按键状态
        with contextlib.suppress(Exception):  # 静默忽略异常
            return self.dev.get_controller_inputs() or {}  # 返回控制器输入或空字典
        return {}  # 异常时返回空字典

    def _empty_action(self, buttons: dict[str, Any] | None = None) -> dict[str, Any]:  # 构造空动作字典（位姿置单位四元数）
        button_state = {} if buttons is None else dict(buttons)  # 复制按键状态
        gripper_action = self._parse_actions(button_state) if self.gripper else [0]  # 解析夹爪动作（未启用夹爪则为中性）
        return {  # 返回动作字典
            "pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # 位姿：原点加单位四元数
            "buttons": button_state,  # 原始按键状态
            "gripper": gripper_action,  # 夹爪动作
            "meta": {  # 元信息开始
                "id": self.name,  # 设备名
                "side": self.side,  # 侧别
                "transport": self.transport,  # 传输方式
                "t": time.time(),  # 时间戳
            },  # 元信息结束
        }  # 动作字典结束

    # -------------------- main read --------------------

    def read(self) -> dict[str, Any]:  # 读取最新控制器位姿、按键与夹爪动作
        """Read the latest controller pose, buttons, and gripper action."""
        # 中文释义：读取最新控制器位姿、按键与夹爪动作。
        if not self._has_cal and self.pose_source_available():  # 若尚未标定但来源已有样本
            self.recalibrate()  # 先执行标定

        buttons = self._current_buttons()  # 读取按键状态
        if not self._has_cal:  # 若仍未标定
            return self._empty_action(buttons)  # 返回空动作

        rw_pw = tlp.read_pose(self.dev, self.source)  # 读取一帧原始位姿
        if rw_pw is None:  # 若无位姿
            return self._empty_action(buttons)  # 返回空动作

        rw, pw = rw_pw  # 解包旋转与位置
        rw = tlp.orthonormalize(rw)  # 正交化旋转

        rloc = self.R0.T @ rw  # 相对标定原点的旋转
        ploc = self.R0.T @ (pw - self.p0)  # 相对标定原点的位置

        axes = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float)  # 坐标轴重映射矩阵
        rloc = axes @ rloc @ axes.T  # 重映射旋转
        ploc = axes @ ploc  # 重映射位置

        qw, qx, qy, qz = tlp.quat_wxyz_from_R(rloc)  # 由旋转矩阵转为四元数
        gripper_action = self._parse_actions(buttons) if self.gripper else [0]  # 解析夹爪动作

        return {  # 返回动作字典
            "pose": [  # 位姿列表开始
                float(ploc[0]),  # x 位置
                float(ploc[1]),  # y 位置
                float(ploc[2]),  # z 位置
                qw,  # 四元数 w
                qx,  # 四元数 x
                qy,  # 四元数 y
                qz,  # 四元数 z
            ],  # 位姿列表结束
            "buttons": buttons,  # 原始按键状态
            "gripper": gripper_action,  # 夹爪动作
            "meta": {  # 元信息开始
                "id": self.name,  # 设备名
                "side": self.side,  # 侧别
                "transport": self.transport,  # 传输方式
                "t": time.time(),  # 时间戳
            },  # 元信息结束
        }  # 动作字典结束

    def get_action(self):  # 返回最新控制器动作字典
        """Return the latest controller action dictionary."""
        # 中文释义：返回最新控制器动作字典。
        return self.read()  # 转调 read

    def close(self) -> None:  # 关闭底层传输
        """Close the underlying transport when it exposes a close method."""
        # 中文释义：当底层传输提供 close 方法时关闭它。
        with contextlib.suppress(Exception):  # 静默忽略关闭异常
            self.vr.close()  # 关闭设备上下文


class ZMQViveController(BaseViveController):  # 基于控制器 ZMQ 快照的 Vive 控制器读取器
    """Vive controller reader backed by controller ZMQ snapshots."""
    # 中文释义：由控制器 ZMQ 快照驱动的 Vive 控制器读取器。

    # 初始化 ZMQ 控制器读取器，解析端点与主题别名
    def __init__(
        self,  # self 实例参数
        controller_id: str = "controller_1",  # 控制器名（默认 controller_1）
        side: str = "left",  # 控制器左右侧
        *,  # 以下为仅关键字参数
        source: str = "auto",  # 位姿来源
        endpoint: str | None = None,  # 端点
        topic: str | None = None,  # 主题
        zmq_endpoint: str | None = None,  # 端点旧别名
        zmq_topic: str | None = None,  # 主题旧别名
        discovery_timeout_sec: float = 3.0,  # 发现超时（秒）
        recv_timeout_ms: int = 100,  # 接收超时（毫秒）
        stale_timeout_sec: float = 0.5,  # 陈旧超时（秒）
        gripper_callback: Callable[[int], None] | None = None,  # 夹爪回调
        haptics: bool = True,  # 是否启用触觉
    ) -> None:  # 返回 None
        endpoint = self._resolve_alias(  # 解析端点及旧别名
            value=endpoint,  # 主端点值
            alias=zmq_endpoint,  # 别名值
            default=DEFAULT_ZMQ_ENDPOINT,  # 默认端点
            value_name="endpoint",  # 主值名
            alias_name="zmq_endpoint",  # 别名名
        )  # 解析结束
        topic = self._resolve_alias(  # 解析主题及旧别名
            value=topic,  # 主主题值
            alias=zmq_topic,  # 别名值
            default=DEFAULT_ZMQ_TOPIC,  # 默认主题
            value_name="topic",  # 主值名
            alias_name="zmq_topic",  # 别名名
        )  # 解析结束
        self.zmq_endpoint = endpoint  # 保存 ZMQ 端点
        self.zmq_topic = topic  # 保存 ZMQ 主题
        super().__init__(  # 调用基类初始化
            controller_id=controller_id,  # 控制器名
            side=side,  # 侧别
            source=source,  # 位姿来源
            transport="zmq",  # 传输方式为 zmq
            endpoint=endpoint,  # 端点
            topic=topic,  # 主题
            discovery_timeout_sec=discovery_timeout_sec,  # 发现超时
            recv_timeout_ms=recv_timeout_ms,  # 接收超时
            stale_timeout_sec=stale_timeout_sec,  # 陈旧超时
            gripper_callback=gripper_callback,  # 夹爪回调
            haptics=haptics,  # 触觉开关
        )  # 初始化结束

    def _init_backend(  # 构造 ZMQ 追踪器上下文作为后端
        self,  # self 实例参数
        *,  # 仅关键字参数
        endpoint: str | None,  # 端点
        topic: str | None,  # 主题
        discovery_timeout_sec: float,  # 发现超时
        recv_timeout_ms: int,  # 接收超时
        stale_timeout_sec: float,  # 陈旧超时
    ) -> tuple[Any, None]:  # 返回 (设备上下文, None)
        return (  # 返回二元组
            tracker_zmq_context(  # 创建 ZMQ 上下文
                endpoint=endpoint or DEFAULT_ZMQ_ENDPOINT,  # 端点（缺省用默认值）
                topic=topic or DEFAULT_ZMQ_TOPIC,  # 主题（缺省用默认值）
                discovery_timeout_sec=discovery_timeout_sec,  # 发现超时
                recv_timeout_ms=recv_timeout_ms,  # 接收超时
                stale_timeout_sec=stale_timeout_sec,  # 陈旧超时
            ),  # 上下文构造结束
            None,  # VR 系统为 None
        )  # 二元组结束

    def _resolve_controller(self, side: str, fallback_id: str):  # 解析 ZMQ 中的控制器设备
        dev, last_device_names = self._resolve_registry_controller(side, fallback_id)  # 按注册表查找
        if dev is not None:  # 若找到
            return dev  # 返回设备
        raise RuntimeError(  # 构造错误信息
            f"No Vive controller samples received via ZMQ from {self.endpoint} "  # 未收到样本及端点信息
            f"[{self.topic}]. Received devices: {last_device_names!r}. "  # 已收到设备列表
            "Is ViveControllerZMQServer or another compatible publisher "  # 提示检查发布服务器
            "running with the same topic?",  # 提示主题一致
        )  # 结束 raise


class SurviveViveController(BaseViveController):  # 基于 libsurvive/pysurvive 的 Vive 控制器读取器
    """Vive controller reader backed by libsurvive/pysurvive."""
    # 中文释义：由 libsurvive/pysurvive 驱动的 Vive 控制器读取器。

    # 初始化 libsurvive 控制器读取器
    def __init__(
        self,  # self 实例参数
        controller_id: str = "controller_1",  # 控制器名
        side: str = "left",  # 控制器左右侧
        *,  # 以下为仅关键字参数
        source: str = "auto",  # 位姿来源
        endpoint: str | None = None,  # 端点（本后端不使用）
        topic: str | None = None,  # 主题（本后端不使用）
        zmq_endpoint: str | None = None,  # 端点旧别名（不使用）
        zmq_topic: str | None = None,  # 主题旧别名（不使用）
        discovery_timeout_sec: float = 3.0,  # 发现超时
        recv_timeout_ms: int = 100,  # 接收超时
        stale_timeout_sec: float = 0.5,  # 陈旧超时
        gripper_callback: Callable[[int], None] | None = None,  # 夹爪回调
        haptics: bool = True,  # 是否启用触觉
    ) -> None:  # 返回 None
        del endpoint, topic, zmq_endpoint, zmq_topic  # 丢弃本后端不使用的参数
        super().__init__(  # 调用基类初始化
            controller_id=controller_id,  # 控制器名
            side=side,  # 侧别
            source=source,  # 位姿来源
            transport="survive",  # 传输方式为 survive
            discovery_timeout_sec=discovery_timeout_sec,  # 发现超时
            recv_timeout_ms=recv_timeout_ms,  # 接收超时
            stale_timeout_sec=stale_timeout_sec,  # 陈旧超时
            gripper_callback=gripper_callback,  # 夹爪回调
            haptics=haptics,  # 触觉开关
        )  # 初始化结束

    def _init_backend(  # 构造 libsurvive 上下文作为后端
        self,  # self 实例参数
        *,  # 仅关键字参数
        endpoint: str | None,  # 端点
        topic: str | None,  # 主题
        discovery_timeout_sec: float,  # 发现超时
        recv_timeout_ms: int,  # 接收超时
        stale_timeout_sec: float,  # 陈旧超时
    ) -> tuple[Any, None]:  # 返回 (设备上下文, None)
        del endpoint, topic, recv_timeout_ms, stale_timeout_sec  # 丢弃不使用参数
        return survive_context(discovery_timeout_sec=discovery_timeout_sec), None  # 创建上下文并返回

    def _resolve_controller(self, side: str, fallback_id: str):  # 解析 libsurvive 中的控制器设备
        dev, _last_device_names = self._resolve_registry_controller(side, fallback_id)  # 按注册表查找
        if dev is not None:  # 若找到
            return dev  # 返回设备
        raise RuntimeError(  # 构造错误信息
            "No controller-like devices received via libsurvive. Are base stations on?",  # 错误信息：未收到类控制器设备
        )  # 结束 raise


class OpenVRViveController(BaseViveController):  # 基于 SteamVR/OpenVR 的 Vive 控制器读取器
    """Vive controller reader backed by SteamVR/OpenVR."""
    # 中文释义：由 SteamVR/OpenVR 驱动的 Vive 控制器读取器。

    # 初始化 OpenVR 控制器读取器
    def __init__(
        self,  # self 实例参数
        controller_id: str = "controller_1",  # 控制器名
        side: str = "left",  # 控制器左右侧
        *,  # 以下为仅关键字参数
        source: str = "auto",  # 位姿来源
        endpoint: str | None = None,  # 端点（本后端不使用）
        topic: str | None = None,  # 主题（本后端不使用）
        zmq_endpoint: str | None = None,  # 端点旧别名（不使用）
        zmq_topic: str | None = None,  # 主题旧别名（不使用）
        discovery_timeout_sec: float = 3.0,  # 发现超时
        recv_timeout_ms: int = 100,  # 接收超时
        stale_timeout_sec: float = 0.5,  # 陈旧超时
        gripper_callback: Callable[[int], None] | None = None,  # 夹爪回调
        haptics: bool = True,  # 是否启用触觉
    ) -> None:  # 返回 None
        del endpoint, topic, zmq_endpoint, zmq_topic  # 丢弃不使用参数
        super().__init__(  # 调用基类初始化
            controller_id=controller_id,  # 控制器名
            side=side,  # 侧别
            source=source,  # 位姿来源
            transport="openvr",  # 传输方式为 openvr
            discovery_timeout_sec=discovery_timeout_sec,  # 发现超时
            recv_timeout_ms=recv_timeout_ms,  # 接收超时
            stale_timeout_sec=stale_timeout_sec,  # 陈旧超时
            gripper_callback=gripper_callback,  # 夹爪回调
            haptics=haptics,  # 触觉开关
        )  # 初始化结束

    def _init_backend(  # 初始化 OpenVR 后端
        self,  # self 实例参数
        *,  # 仅关键字参数
        endpoint: str | None,  # 端点
        topic: str | None,  # 主题
        discovery_timeout_sec: float,  # 发现超时
        recv_timeout_ms: int,  # 接收超时
        stale_timeout_sec: float,  # 陈旧超时
    ) -> tuple[Any, Any]:  # 返回 (VR 封装, VR 系统)
        del endpoint, topic, discovery_timeout_sec, recv_timeout_ms, stale_timeout_sec  # 丢弃未使用参数
        if openvr is None:  # 若 openvr 不可用
            raise RuntimeError(  # 构造错误信息
                "Vive controller support requires 'openvr' (pip install openvr) "  # 错误信息第一行
                "and a working SteamVR installation.",  # 错误信息第二行
            ) from _OPENVR_IMPORT_ERROR  # 抛出并保留导入原因
        vr = triad_openvr()  # 创建 OpenVR 设备封装
        return vr, vr.vrsystem  # 返回封装与 VR 系统

    def _resolve_controller(self, side: str, fallback_id: str):  # 解析 OpenVR 中的控制器设备
        if openvr is None:  # 若 openvr 不可用
            raise RuntimeError(  # 构造错误信息
                "Vive controller support requires 'openvr' (pip install openvr) "  # 错误信息第一行
                "and a working SteamVR installation.",  # 错误信息第二行
            ) from _OPENVR_IMPORT_ERROR  # 抛出并保留导入原因

        if side:  # 若指定了侧别
            for dev in self.vr.devices.values():  # 遍历全部设备
                if getattr(dev, "device_class", "") != "Controller":  # 跳过非控制器
                    continue  # 继续下一个
                if self._openvr_controller_role(dev) == side:  # 若设备角色匹配该侧
                    return dev  # 返回该设备

        if fallback_id in self.vr.devices:  # 若回退名在设备表中
            return self.vr.devices[fallback_id]  # 返回该设备
        for dev in self.vr.devices.values():  # 否则遍历设备
            if getattr(dev, "device_class", "") == "Controller":  # 找到第一个控制器
                return dev  # 返回该设备
        raise RuntimeError("No Vive controllers found. Is SteamVR running?")  # 未找到则报错


def _controller_class_for_transport(transport: str) -> type[BaseViveController]:  # 按传输方式选择控制器类
    normalized = BaseViveController._normalize_transport(transport)  # 归一化传输方式
    controller_classes: dict[str, type[BaseViveController]] = {  # 传输方式到控制器类的映射
        "openvr": OpenVRViveController,  # OpenVR 后端
        "survive": SurviveViveController,  # libsurvive 后端
        "zmq": ZMQViveController,  # ZMQ 后端
    }  # 映射结束
    try:  # 尝试取映射项
        return controller_classes[normalized]  # 返回对应类
    except KeyError:  # 捕获键不存在
        raise ValueError(f"Unsupported controller transport: {transport!r}") from None  # 报不支持传输方式


def ViveController(  # 控制器工厂函数：按传输方式创建控制器
    controller_id: str = "controller_1",  # 控制器名
    side: str = "left",  # 控制器左右侧
    *,  # 以下为仅关键字参数
    source: str = "auto",  # 位姿来源
    transport: str = "zmq",  # 传输方式（默认 zmq）
    endpoint: str | None = None,  # 端点
    topic: str | None = None,  # 主题
    zmq_endpoint: str | None = None,  # 端点旧别名
    zmq_topic: str | None = None,  # 主题旧别名
    discovery_timeout_sec: float = 3.0,  # 发现超时
    recv_timeout_ms: int = 100,  # 接收超时
    stale_timeout_sec: float = 0.5,  # 陈旧超时
    gripper_callback: Callable[[int], None] | None = None,  # 夹爪回调
    haptics: bool = True,  # 是否启用触觉
) -> BaseViveController:  # 返回控制器基类实例
    """Create a Vive controller using the requested backend transport."""
    # 中文释义：按请求的后端传输方式创建 Vive 控制器。
    controller_cls = _controller_class_for_transport(transport)  # 选择控制器类
    return controller_cls(  # 实例化并返回
        controller_id=controller_id,  # 控制器名
        side=side,  # 侧别
        source=source,  # 位姿来源
        endpoint=endpoint,  # 端点
        topic=topic,  # 主题
        zmq_endpoint=zmq_endpoint,  # 端点旧别名
        zmq_topic=zmq_topic,  # 主题旧别名
        discovery_timeout_sec=discovery_timeout_sec,  # 发现超时
        recv_timeout_ms=recv_timeout_ms,  # 接收超时
        stale_timeout_sec=stale_timeout_sec,  # 陈旧超时
        gripper_callback=gripper_callback,  # 夹爪回调
        haptics=haptics,  # 触觉开关
    )  # 实例化结束


class ViveControllerZMQServer:  # 通过 ZMQ 发布原始 SteamVR 控制器样本的服务器
    """Publish raw SteamVR/OpenVR Vive controller samples over ZMQ."""
    # 中文释义：通过 ZMQ 发布原始 SteamVR/OpenVR Vive 控制器样本。

    # 初始化 SteamVR 侧发布服务器
    def __init__(
        self,  # self 实例参数
        controller_id: str = "controller_1",  # 控制器名
        side: str = "left",  # 控制器左右侧
        *,  # 以下为仅关键字参数
        bind_endpoint: str = "tcp://*:5558",  # ZMQ 绑定地址
        topic: str = DEFAULT_BRIDGE_TOPIC,  # ZMQ 主题
        rate_hz: float = 120.0,  # 发布频率（Hz）
        publish_all: bool = False,  # 是否发布全部控制器
        poll_events: bool = True,  # 是否轮询 OpenVR 事件
    ) -> None:  # 返回 None
        """Initialize the SteamVR-side publisher."""
        # 中文释义：初始化 SteamVR 侧发布服务器。
        self.vr = triad_openvr()  # 创建 OpenVR 设备封装
        self.vrsystem = self.vr.vrsystem  # 取出 VR 系统
        self.publisher = tracker_zmq_publisher(  # 创建 ZMQ 快照发布器
            bind_endpoint=bind_endpoint,  # 绑定地址
            topic=topic,  # 主题
        )  # 发布器构造结束
        self.controller_id = controller_id  # 保存控制器名
        self.side = BaseViveController._normalize_side(side)  # 归一化侧别
        self.bind_endpoint = bind_endpoint  # 保存绑定地址
        self.topic = topic  # 保存主题
        self.rate_hz = float(rate_hz)  # 保存发布频率
        self.publish_all = bool(publish_all)  # 保存发布全部标志
        self.poll_events = bool(poll_events)  # 保存事件轮询标志
        self._selected_dev = None if self.publish_all else self._resolve_controller()  # 发布全部时无选中设备，否则立即解析
        self._last_published_device_names: tuple[str, ...] = ()  # 上次发布的设备名元组
        self._last_published_device_formats: dict[str, tuple[str, ...]] = {}  # 上次发布的设备格式映射

    def _controller_role(self, dev) -> str | None:  # 查询设备的 OpenVR 左右手角色
        ov = _require_openvr()  # 确保 openvr 可用
        with contextlib.suppress(Exception):  # 静默忽略异常
            role = self.vrsystem.getControllerRoleForTrackedDeviceIndex(dev.index)  # 按索引查询角色
            if role == ov.TrackedControllerRole_LeftHand:  # 若为左手
                return "left"  # 返回 left
            if role == ov.TrackedControllerRole_RightHand:  # 若为右手
                return "right"  # 返回 right
        return None  # 返回 None

    def _controller_items(self) -> list[tuple[str, Any]]:  # 列出全部控制器设备
        return [  # 列表推导开始
            (name, dev)  # 名字与设备对象
            for name, dev in sorted(self.vr.devices.items())  # 按名字排序遍历设备
            if getattr(dev, "device_class", "") == "Controller"  # 只保留控制器
        ]  # 列表推导结束

    def _resolve_controller(self):  # 解析要发布的控制器
        requested = (self.controller_id or "").strip()  # 请求名（去空白）
        requested_lower = requested.lower()  # 请求名小写

        if self.side:  # 若指定了侧别
            for _, dev in self._controller_items():  # 遍历控制器
                if self._controller_role(dev) == self.side:  # 若角色匹配该侧
                    return dev  # 返回该设备
            names = [name for name, _ in self._controller_items()]  # 收集已发现控制器名
            raise RuntimeError(  # 构造错误信息
                f"No Vive controller with OpenVR role {self.side!r} found. "  # 未找到该角色控制器
                f"Discovered controllers: {names!r}. Use side='any' with an "  # 列出已发现控制器
                "explicit controller_id if SteamVR roles are unavailable.",  # 提示改用 side=any
            )  # 结束 raise

        if requested in self.vr.devices:  # 若请求名在设备表中
            dev = self.vr.devices[requested]  # 取出设备
            if getattr(dev, "device_class", "") == "Controller":  # 且确为控制器
                return dev  # 返回该设备

        for name, dev in self._controller_items():  # 遍历控制器
            serial = BaseViveController._device_serial(dev, name)  # 取序列号
            if name.lower() == requested_lower or serial.lower() == requested_lower:  # 名字或序列号匹配请求名
                return dev  # 返回该设备

        names = [name for name, _ in self._controller_items()]  # 收集已发现控制器名
        raise RuntimeError(  # 构造错误信息
            f"No Vive controller matching controller_id={requested!r} found. "  # 未找到匹配控制器
            f"Discovered controllers: {names!r}.",  # 列出已发现控制器
        )  # 结束 raise

    def _publish_name(self, name: str, dev) -> str:  # 计算发布时使用的设备名
        role = self._controller_role(dev)  # 查询设备角色
        if role:  # 若角色已知
            return f"controller_{role}"  # 用角色命名
        return name  # 否则用原名

    def _publish_devices(self) -> dict[str, Any]:  # 决定本次要发布的设备映射
        if self.publish_all:  # 若发布全部
            return {  # 返回全部控制器映射
                self._publish_name(name, dev): dev  # 按角色命名
                for name, dev in self._controller_items()  # 遍历控制器
            }  # 字典推导结束

        selected = self._selected_dev  # 否则取选中设备
        if selected is None:  # 若无选中设备
            return {}  # 返回空映射
        for name, dev in self._controller_items():  # 遍历控制器
            if dev is selected:  # 找到选中设备
                return {self._publish_name(name, dev): dev}  # 返回其映射
        return {self._publish_name(self.controller_id, selected): selected}  # 未在表中则按控制器名发布

    def publish_once(self) -> int:  # 发布一次控制器快照并返回发布数量
        """Publish one controller snapshot and return the number of devices sent."""
        # 中文释义：发布一次控制器快照并返回发送的设备数量。
        if self.poll_events:  # 若启用事件轮询
            with contextlib.suppress(Exception):  # 静默忽略异常
                self.vr.poll_vr_events()  # 轮询 OpenVR 事件
        devices = self._publish_devices()  # 确定要发布的设备
        self._last_published_device_names = tuple(sorted(str(name) for name in devices))  # 记录排序后的设备名
        count = self.publisher.publish_snapshot(devices)  # 发布快照并取数量
        self._last_published_device_formats = self.publisher.last_device_formats  # 记录发布格式
        return count  # 返回数量

    @property  # 属性装饰器
    def last_published_device_names(self) -> tuple[str, ...]:  # 最近一次发布的设备名
        """Return the device names included in the most recent snapshot."""
        # 中文释义：返回最近一次快照包含的设备名。
        return self._last_published_device_names  # 返回设备名元组

    @property  # 属性装饰器
    def last_published_device_formats(self) -> dict[str, tuple[str, ...]]:  # 最近一次发布的设备格式
        """Return pose/button formats included in the most recent snapshot."""
        # 中文释义：返回最近一次快照包含的位姿/按键格式。
        return dict(self._last_published_device_formats)  # 返回格式映射副本

    def run_forever(self, rate_hz: float | None = None) -> None:  # 持续发布直到中断
        """Publish controller samples until interrupted."""
        # 中文释义：持续发布控制器样本直到中断。
        hz = self.rate_hz if rate_hz is None else float(rate_hz)  # 取发布频率
        period_sec = 0.0 if hz <= 0.0 else 1.0 / hz  # 由频率计算周期，非正则无延时
        try:  # 捕获 Ctrl+C
            while True:  # 无限循环发布
                self.publish_once()  # 发布一次
                if period_sec > 0.0:  # 若周期为正
                    time.sleep(period_sec)  # 睡眠一个周期
        except KeyboardInterrupt:  # 捕获 Ctrl+C
            return  # 安静退出

    serve_forever = run_forever  # serve_forever 与 run_forever 同义

    def close(self) -> None:  # 关闭服务器
        """Close the ZMQ publisher backing this server."""
        # 中文释义：关闭该服务器背后的 ZMQ 发布器。
        with contextlib.suppress(Exception):  # 静默忽略关闭异常
            self.publisher.close()  # 关闭发布器


__all__ = [  # 定义本模块对外公开的符号列表
    "BaseViveController",  # 控制器基类
    "OpenVRViveController",  # OpenVR 控制器
    "SurviveViveController",  # libsurvive 控制器
    "ViveController",  # 控制器工厂函数
    "ViveControllerZMQServer",  # 控制器 ZMQ 服务器
    "ZMQViveController",  # ZMQ 控制器读取器
]  # 列表结束
