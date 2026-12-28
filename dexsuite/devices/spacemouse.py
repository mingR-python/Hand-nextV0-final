"""3Dconnexion SpaceMouse reader with cross-platform backends.

Backend selection:
- Linux: evdev (reads /dev/input/eventX)
- macOS / Windows (and Linux fallback): hid (HIDAPI wrapper)
"""
# 中文释义：带跨平台后端的 3Dconnexion SpaceMouse 读取器。
# 后端选择：Linux 用 evdev（读取 /dev/input/eventX）；macOS / Windows（及 Linux 回退）用 hid（HIDAPI 封装）。

from __future__ import annotations  # 启用延迟注解求值

import contextlib  # 上下文管理器工具，用于静默抑制异常
import struct  # 二进制数据打包/解包，用于解析 HID 报表
import sys  # 系统模块，用于判断平台
import threading  # 线程模块，用于后台读取循环
import time  # 时间模块，用于睡眠与轮询
from typing import Any  # 引入 Any 类型标注

from dexsuite.devices.device import Device  # 导入设备基类

VENDOR_3DCONNEXION = 0x256F  # common 3Dconnexion vendor ID：3Dconnexion 常见厂商 ID


class Spacemouse(Device):
    """Read 6-DoF SpaceMouse input and expose it as a DexSuite action dict."""
    # 中文释义：读取 6 自由度 SpaceMouse 输入并将其暴露为 DexSuite 动作字典。

    def __init__(
        self,
        path_or_ids: object,
        controller: str,
        normalized: bool,
        pos_sens: float = 1.0,
        rot_sens: float = 1.0,
        gripper: bool = True,
        deadzone: float = 0.0,
    ) -> None:
        """Create a SpaceMouse reader.

        Args:
            path_or_ids: Backend selector / device locator.
                - Linux evdev: "/dev/input/eventX"
                - HID backend: a bytes path returned by hid.enumerate()
                - Tuple[int, int]: (vendor_id, product_id)
                - None/other: auto-select the first matching device.
            controller: Must be "OSCPose" (6D pose delta).
            normalized: If True, Device.get_action() clips pose to [-1, 1].
            pos_sens: Translation sensitivity multiplier.
            rot_sens: Rotation sensitivity multiplier.
            gripper: If True, exposes "gripper" and maps a button toggle to it.
            deadzone: Deadzone threshold.
                - If > 1.0, interpreted as raw counts (HID) or raw abs units (evdev).
                - If <= 1.0, interpreted as normalized units in [-1, 1].
        """
        # 中文释义：创建 SpaceMouse 读取器。path_or_ids 为后端选择器/设备定位符
        # （evdev 设备路径、HID 字节路径、(vendor_id, product_id) 元组或 None 自动选择）；
        # controller 必须为 "OSCPose"；normalized 为真时对 pose 做 [-1,1] 裁剪；
        # pos_sens/rot_sens 为平动/转动灵敏度；gripper 为真时暴露夹爪并映射按钮切换；deadzone 为死区阈值。
        super().__init__(controller, normalized, gripper)  # 调用基类初始化
        if controller != "OSCPose":  # SpaceMouse 只支持 OSCPose 控制器
            raise ValueError("Spacemouse only supports controller='OSCPose'.")  # 否则报错

        self.pos_sens = float(pos_sens)  # 平动灵敏度（转 float）
        self.rot_sens = float(rot_sens)  # 转动灵敏度（转 float）
        self.deadzone = float(deadzone)  # 死区阈值（转 float）

        self._backend = self._select_backend(path_or_ids)  # 选择后端（evdev 或 hid）
        self._evdev: dict[str, Any] | None = None  # evdev 后端资源字典
        self._hid: Any | None = None  # hid 模块引用
        self._hid_buttons_prev: int = 0  # HID 上一次按钮状态

        self.dev: Any | None = None  # 底层设备对象
        self.run = False  # 读取循环运行标志
        self.t: threading.Thread | None = None  # 后台读取线程

        self.gripper_state = False  # 夹爪当前状态
        self.action = {  # 初始化动作字典
            "pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 6 维位姿（平动+转动）
            "reset": [0],  # 复位动作
            "event": None,  # 事件载荷
            "meta": {"path": path_or_ids, "backend": self._backend},  # 元信息：路径与后端
        }
        if self.gripper:  # 若启用夹爪
            self.action["gripper"] = [0.0]  # 添加夹爪动作初值

        self._axis_values = [0.0] * 6  # normalized [-1, 1] for both backends：6 轴归一化值
        self._axis_thres = [0.0] * 6  # per-axis normalized threshold：每轴归一化阈值

        # evdev-only calibration evdev 专用标定
        self._axis_codes: list[int] = []  # evdev 各轴对应的事件码
        self._code_to_index: dict[int, int] = {}  # 事件码到轴索引的映射
        self._axis_scale = [1.0] * 6  # 1/max_range per axis：每轴比例（量程倒数）
        self._axis_zero = [0.0] * 6  # baseline centers (raw)：每轴原始基准中心

        self._open_device(path_or_ids)  # 打开底层设备
        self._init_axis_calibration()  # 初始化轴标定参数

        self.run = True  # 置运行标志为真
        self.t = threading.Thread(target=self._read_loop, daemon=True)  # 创建守护线程运行读取循环
        self.t.start()  # 启动读取线程

    # ------------------------- backend selection -------------------------

    def _select_backend(self, path_or_ids: object) -> str:
        # Explicit evdev path forces evdev backend：显式 evdev 路径强制使用 evdev 后端
        if isinstance(path_or_ids, (bytes, bytearray, str)):  # 若传入的是路径
            path = (  # 将 bytes/bytearray 解码为字符串，str 则直接使用
                path_or_ids.decode("utf-8", errors="ignore")  # 解码 bytes 路径
                if isinstance(path_or_ids, (bytes, bytearray))  # 仅当为 bytes 类型时解码
                else str(path_or_ids)  # 字符串则原样
            )
            if "/dev/input/event" in path:  # 路径含 evdev 设备前缀
                return "evdev"  # 选择 evdev 后端

        if sys.platform.startswith("linux") and self._can_import("evdev"):  # Linux 且可导入 evdev
            return "evdev"  # 选择 evdev 后端

        if self._can_import("hid"):  # 可导入 hid 时
            return "hid"  # 选择 hid 后端

        if sys.platform.startswith("linux"):  # Linux 上两者都不可用
            raise RuntimeError(  # 抛错提示安装依赖
                "SpaceMouse support requires 'evdev' (Linux) or a HIDAPI wrapper "
                "providing the 'hid' module (pip install hidapi).",
            )
        raise RuntimeError(  # 其他平台需 HIDAPI
            "SpaceMouse support requires a HIDAPI wrapper providing the 'hid' module "
            "(pip install hidapi).",
        )

    @staticmethod
    def _can_import(name: str) -> bool:
        # 判断指定模块能否被导入
        try:  # 尝试导入
            __import__(name)  # 动态导入模块
            return True  # 成功返回 True
        except Exception:  # 失败
            return False  # 返回 False

    # ------------------------- device open / find -------------------------

    def _open_device(self, path_or_ids: object) -> None:
        # 根据后端打开对应设备
        if self._backend == "evdev":  # evdev 后端
            self._open_evdev(path_or_ids)  # 打开 evdev 设备
        else:  # hid 后端
            self._open_hid(path_or_ids)  # 打开 HID 设备

    def _open_evdev(self, path_or_ids: object) -> None:
        # 打开 evdev 后端设备
        try:  # 尝试导入 evdev 库
            from evdev import InputDevice, ecodes, list_devices  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(  # 导入失败抛错并提示安装
                "SpaceMouse evdev backend requires 'evdev' (pip install evdev).",
            ) from e

        self._evdev = {  # 保存 evdev 相关符号
            "InputDevice": InputDevice,  # InputDevice 类
            "ecodes": ecodes,  # 事件码常量
            "list_devices": list_devices,  # 列出设备函数
        }

        # Axis mapping/order from evdev 按 evdev 约定定义轴映射顺序
        self._axis_codes = [  # 六轴对应的事件码列表
            ecodes.ABS_X,  # index 0：X 轴
            ecodes.ABS_Y,  # index 1：Y 轴
            ecodes.ABS_Z,  # index 2：Z 轴
            ecodes.ABS_RX,  # index 3：绕 X 旋转
            ecodes.ABS_RY,  # index 4：绕 Y 旋转
            ecodes.ABS_RZ,  # index 5：绕 Z 旋转
        ]
        self._code_to_index = {c: i for i, c in enumerate(self._axis_codes)}  # 构建事件码到索引的反查表

        dev = None  # 待打开的 evdev 设备，初始为 None
        if isinstance(path_or_ids, (bytes, bytearray, str)):  # 传入为路径
            path = (  # 解码/规范化路径
                path_or_ids.decode("utf-8", errors="ignore")  # bytes 解码
                if isinstance(path_or_ids, (bytes, bytearray))  # 仅当 bytes 类型
                else str(path_or_ids)  # str 原样
            )
            if "/event" in path:  # 路径含 /event（直接指向设备节点）
                dev = InputDevice(path)  # 直接打开该设备
            else:  # 路径不含 /event（可能不是有效设备路径）
                dev = self._find_evdev_candidate()  # 自动查找候选设备
        elif (  # 传入为 (vendor_id, product_id) 元组
            isinstance(path_or_ids, tuple)  # 是元组
            and len(path_or_ids) == 2  # 长度为 2
            and all(isinstance(x, int) for x in path_or_ids)  # 两项均为整数
        ):
            vid, pid = path_or_ids  # 解包厂商 ID 与产品 ID
            dev = self._find_evdev_candidate(vid=int(vid), pid=int(pid))  # 按 ID 查找设备
        else:  # 其他情况
            dev = self._find_evdev_candidate()  # 自动查找候选设备

        if dev is None:  # 未找到设备
            raise OSError("No suitable 3Dconnexion SpaceMouse evdev interface found.")  # 抛错

        # Optional: grab for exclusive access (ignore errors)：可选，独占抓取设备（忽略错误）
        with contextlib.suppress(Exception):  # 忽略异常
            if hasattr(dev, "grab"):  # 设备支持 grab
                dev.grab()  # 独占抓取

        # Nonblocking read 非阻塞读取
        if hasattr(dev, "set_nonblocking"):  # 设备支持非阻塞
            dev.set_nonblocking(True)  # 设为非阻塞模式

        self.dev = dev  # 保存设备对象

    def _find_evdev_candidate(
        self, *, vid: int = VENDOR_3DCONNEXION, pid: int | None = None,
    ):
        # 在 evdev 设备列表中查找匹配的 SpaceMouse 候选
        assert self._evdev is not None  # 确保 evdev 资源已初始化
        InputDevice = self._evdev["InputDevice"]  # 取出 InputDevice 类
        ecodes = self._evdev["ecodes"]  # 取出 ecodes 常量
        list_devices = self._evdev["list_devices"]  # 取出列出设备函数

        best = None  # 记录最佳候选，初始为 None
        for path in list_devices():  # 遍历所有输入设备路径
            with contextlib.suppress(Exception):  # 忽略单个设备的打开异常
                dev = InputDevice(path)  # 打开设备
                name = (getattr(dev, "name", "") or "").lower()  # 设备名转小写
                info = getattr(dev, "info", None)  # 设备信息对象
                v_id = getattr(info, "vendor", None)  # 厂商 ID
                p_id = getattr(info, "product", None)  # 产品 ID

                if vid is not None and v_id != vid:  # 厂商不匹配
                    continue  # 跳过
                if pid is not None and p_id != pid:  # 产品不匹配
                    continue  # 跳过
                if "keyboard" in name or "kmj" in name:  # 排除键盘类设备
                    continue  # 跳过
                caps = dev.capabilities(absinfo=False)  # 读取设备能力
                if ecodes.EV_ABS not in caps:  # 不支持绝对轴事件
                    continue  # 跳过

                best = dev  # 记录为最佳候选
                if "3dconnexion" in name or "spacemouse" in name:  # 名称明确匹配 SpaceMouse
                    return dev  # 直接返回该设备
        return best  # 返回最佳候选（可能为 None）

    def _open_hid(self, path_or_ids: object) -> None:
        # 打开 HID 后端设备
        try:  # 尝试导入 hid 库
            import hid  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(  # 导入失败抛错并提示安装
                "SpaceMouse HID backend requires a HIDAPI wrapper providing the 'hid' module "
                "(pip install hidapi).",
            ) from e

        self._hid = hid  # 保存 hid 模块引用

        path = None  # HID 设备路径，初始为 None
        vid = VENDOR_3DCONNEXION  # 默认厂商 ID
        pid = None  # 默认产品 ID 为 None

        if isinstance(path_or_ids, (bytes, bytearray)):  # 传入为字节路径
            path = bytes(path_or_ids)  # 保存字节路径
        elif isinstance(path_or_ids, str):  # 传入为字符串
            # Some platforms expose the HID path as bytes; accept str as a best-effort.
            # 中文释义：某些平台以 bytes 暴露 HID 路径，这里尽力接受字符串。
            path = path_or_ids.encode("utf-8", errors="ignore")  # 编码为字节路径
        elif (  # 传入为 (vendor_id, product_id) 元组
            isinstance(path_or_ids, tuple)  # 是元组
            and len(path_or_ids) == 2  # 长度为 2
            and all(isinstance(x, int) for x in path_or_ids)  # 两项均为整数
        ):
            vid, pid = int(path_or_ids[0]), int(path_or_ids[1])  # 解包厂商/产品 ID

        if path is None:  # 未指定路径
            path = self._find_hid_candidate_path(vid=vid, pid=pid)  # 自动查找候选路径

        if path is None:  # 未找到候选
            raise OSError("No suitable 3Dconnexion SpaceMouse HID interface found.")  # 抛错

        dev = hid.device()  # 创建 HID 设备对象
        dev.open_path(path)  # 按路径打开设备
        with contextlib.suppress(Exception):  # 忽略异常
            dev.set_nonblocking(1)  # 设为非阻塞
        self.dev = dev  # 保存设备对象

    def _find_hid_candidate_path(self, *, vid: int, pid: int | None) -> bytes | None:
        # 在 HID 枚举结果中查找 SpaceMouse 候选路径
        assert self._hid is not None  # 确保 hid 模块已加载
        items: list[dict[str, Any]] | None  # 声明枚举结果类型

        # hid.enumerate signature varies by wrapper; try a few patterns.
        # 中文释义：hid.enumerate 的签名因封装而异，这里尝试几种调用模式。
        items = None  # 初始为 None
        try:  # 尝试带 vid、pid 调用
            items = self._hid.enumerate(vid, pid or 0)  # type: ignore[arg-type]
        except Exception:  # 失败则置 None
            items = None
        if not items:  # 若无结果
            try:  # 尝试只带 vid 调用
                items = self._hid.enumerate(vid)  # type: ignore[arg-type]
            except Exception:  # 失败置 None
                items = None
        if not items:  # 仍无结果
            try:  # 尝试无参调用
                items = self._hid.enumerate()  # type: ignore[call-arg]
            except Exception:  # 失败置 None
                items = None
            if items:  # 有结果则过滤厂商
                items = [d for d in items if int(d.get("vendor_id", 0)) == vid]  # 只保留匹配厂商的设备

        if not items:  # 最终无候选
            return None  # 返回 None

        best = None  # 记录最佳候选
        for d in items:  # 遍历候选设备
            if pid is not None and int(d.get("product_id", 0)) != int(pid):  # 产品不匹配
                continue  # 跳过
            name = d.get("product_string") or d.get("manufacturer_string") or ""  # 取产品/制造商名
            name = str(name).lower()  # 转小写
            if "3dconnexion" in name or "spacemouse" in name:  # 名称匹配 SpaceMouse
                best = d  # 记录为最佳
                break  # 直接跳出
            best = d  # 否则暂记为最佳
        if not best:  # 无候选
            return None  # 返回 None
        return best.get("path")  # 返回候选设备路径

    # ------------------------------ calibration -----------------------------

    def _init_axis_calibration(self) -> None:
        # 根据后端初始化轴标定
        if self._backend == "evdev":  # evdev 后端
            self._init_evdev_calibration()  # 初始化 evdev 标定
        else:  # hid 后端
            self._init_hid_calibration()  # 初始化 hid 标定

    def _init_evdev_calibration(self) -> None:
        # 初始化 evdev 轴标定（量程、基准、阈值）
        assert self._evdev is not None  # 确保 evdev 资源已加载
        for i, code in enumerate(self._axis_codes):  # 遍历每个轴
            try:  # 尝试读取轴的绝对轴信息
                ai = self.dev.absinfo(code)  # 获取该轴的 absinfo
            except Exception:  # 读取失败
                ai = None  # 置 None

            if ai is not None:  # 成功获取 absinfo
                rng = max(abs(getattr(ai, "min", -512)), abs(getattr(ai, "max", 512)))  # 取量程（min/max 绝对值较大者）
                rng = float(rng if rng else 512.0)  # 若量程为 0 则回退到 512
                self._axis_scale[i] = 1.0 / rng  # 比例系数为量程倒数
                self._axis_zero[i] = float(getattr(ai, "value", 0))  # 基准中心为当前值
                self._axis_thres[i] = (  # 计算该轴阈值
                    min(1.0, self.deadzone / rng)  # 死区>1 视为原始计数，换算为归一化并限制到 1
                    if self.deadzone > 1.0  # 死区大于 1（原始计数模式）
                    else self.deadzone  # 否则死区即归一化阈值
                )
            else:  # 无 absinfo 时使用保守默认
                self._axis_scale[i] = 1.0 / 512.0  # 默认量程 512
                self._axis_zero[i] = 0.0  # 默认基准为 0
                self._axis_thres[i] = (  # 计算阈值
                    self.deadzone if self.deadzone <= 1.0 else self.deadzone / 512.0  # 归一化或按 512 换算
                )

    def _init_hid_calibration(self) -> None:
        # Typical SpaceMouse range is roughly +/-350 counts. Keep conservative defaults.
        # 中文释义：SpaceMouse 典型量程约 ±350 计数，这里使用保守默认值。
        scale = 1.0 / 350.0  # 比例系数为 350 的倒数
        thres = self.deadzone * scale if self.deadzone > 1.0 else self.deadzone  # 死区>1 换算为归一化，否则直接使用
        self._axis_thres = [float(thres)] * 6  # 六轴统一阈值
        self._axis_scale = [scale] * 6  # 六轴统一比例
        self._axis_zero = [0.0] * 6  # 六轴基准均为 0

    # ------------------------------ lifecycle -----------------------------

    def close(self) -> None:
        # 关闭设备并停止读取线程
        self.run = False  # 置停止标志
        if self.t and self.t.is_alive():  # 若读取线程存活
            for _ in range(10):  # 最多等待 10 次
                if not self.t.is_alive():  # 线程已退出
                    break  # 跳出
                time.sleep(0.02)  # 每 20 毫秒检查一次

        if self._backend == "evdev":  # evdev 后端
            with contextlib.suppress(Exception):  # 忽略异常
                if self.dev and hasattr(self.dev, "ungrab"):  # 设备存在且支持 ungrab
                    self.dev.ungrab()  # 释放独占
        else:  # hid 后端
            with contextlib.suppress(Exception):  # 忽略异常
                if self.dev and hasattr(self.dev, "close"):  # 设备存在且支持 close
                    self.dev.close()  # 关闭设备

        self.dev = None  # 清空设备引用

    def __del__(self):
        # 析构时尽力关闭设备
        with contextlib.suppress(Exception):  # 忽略异常
            self.close()  # 调用 close

    # ---------------------------- event reading ---------------------------

    def _read_loop(self) -> None:
        # 根据后端进入对应读取循环
        if self._backend == "evdev":  # evdev 后端
            self._read_evdev()  # 进入 evdev 读取循环
        else:  # hid 后端
            self._read_hid()  # 进入 hid 读取循环

    def _read_evdev(self) -> None:
        # evdev 读取循环
        assert self._evdev is not None  # 确保 evdev 资源已加载
        ecodes = self._evdev["ecodes"]  # 取出事件码常量

        btn_left = getattr(ecodes, "BTN_0", 0x100)  # 左键事件码（默认 0x100）
        btn_right = getattr(ecodes, "BTN_1", 0x101)  # 右键事件码（默认 0x101）

        while self.run:  # 循环直到关闭
            if not self.dev:  # 设备不存在
                time.sleep(0.005)  # 短暂等待
                continue  # 继续循环

            try:  # 尝试读取单个事件
                ev = self.dev.read_one()  # 非阻塞读取一个事件
            except BlockingIOError:  # 无数据可读
                ev = None  # 置 None
            except OSError:  # 设备 I/O 错误
                break  # 退出循环
            except Exception:  # 其他异常
                ev = None  # 置 None

            if ev is None:  # 无事件
                time.sleep(0.002)  # 短暂等待
                continue  # 继续循环

            if ev.type == ecodes.EV_ABS and ev.code in self._code_to_index:  # 绝对轴事件且已知
                idx = self._code_to_index[ev.code]  # 取该轴索引
                norm = (float(ev.value) - self._axis_zero[idx]) * self._axis_scale[idx]  # 减去基准并缩放为归一化值
                if abs(norm) < self._axis_thres[idx]:  # 小于死区
                    norm = 0.0  # 置零
                self._axis_values[idx] = max(-1.0, min(1.0, norm))  # 裁剪到 [-1,1]
                self._update_action_from_axes()  # 用当前轴值更新动作
            elif ev.type == ecodes.EV_KEY:  # 按键事件
                if ev.code == btn_right and ev.value == 1 and self.gripper:  # 右键按下且启用夹爪
                    self._toggle_gripper()  # 切换夹爪状态
                elif ev.code == btn_left:  # 左键事件
                    self.action["reset"] = [1 if ev.value == 1 else 0]  # 按下为 1，松开为 0

    def _read_hid(self) -> None:
        # HID 读取循环
        # HID report IDs used by many 3Dconnexion devices:
        # 1: translation, 2: rotation, 3: buttons
        # 中文释义：许多 3Dconnexion 设备使用的 HID 报表 ID：1 为平移、2 为旋转、3 为按钮。
        left_mask = 1 << 0  # 左键位掩码（第 0 位）
        right_mask = 1 << 1  # 右键位掩码（第 1 位）

        while self.run:  # 循环直到关闭
            if not self.dev:  # 设备不存在
                time.sleep(0.005)  # 短暂等待
                continue  # 继续循环

            try:  # 尝试读取数据
                data = self.dev.read(64)  # 读取最多 64 字节
            except Exception:  # 读取异常
                data = None  # 置 None

            if not data:  # 无数据
                time.sleep(0.002)  # 短暂等待
                continue  # 继续循环

            buf = data if isinstance(data, (bytes, bytearray)) else bytes(data)  # 统一转为字节缓冲
            if not buf:  # 空缓冲
                time.sleep(0.002)  # 短暂等待
                continue  # 继续循环

            report_id = buf[0]  # 取出报表 ID（首字节）
            if report_id in (1, 2) and len(buf) >= 7:  # 平移/旋转报表且长度足够
                x, y, z = struct.unpack_from("<hhh", buf, 1)  # 从第 1 字节解包三个有符号短整型
                if report_id == 1:  # 平移报表
                    self._set_axis(0, x)  # 设置 X 轴
                    self._set_axis(1, y)  # 设置 Y 轴
                    self._set_axis(2, z)  # 设置 Z 轴
                else:  # 旋转报表
                    self._set_axis(3, x)  # 设置绕 X 旋转
                    self._set_axis(4, y)  # 设置绕 Y 旋转
                    self._set_axis(5, z)  # 设置绕 Z 旋转
                self._update_action_from_axes()  # 更新动作
            elif report_id == 3:  # 按钮报表
                buttons = 0  # 按钮位图初值
                if len(buf) >= 3:  # 长度足够按双字节解析
                    buttons = int.from_bytes(buf[1:3], "little")  # 按小端解析两个字节
                elif len(buf) >= 2:  # 长度仅够一个字节
                    buttons = int(buf[1])  # 解析单字节

                left = bool(buttons & left_mask)  # 左键是否按下
                right = bool(buttons & right_mask)  # 右键是否按下

                if self.gripper and right and not (self._hid_buttons_prev & right_mask):  # 右键由松开到按下且启用夹爪
                    self._toggle_gripper()  # 切换夹爪

                self.action["reset"] = [1 if left else 0]  # 左键按下为 1
                self._hid_buttons_prev = buttons  # 记录本次按钮状态

    def _set_axis(self, idx: int, raw: int) -> None:
        # 设置某轴原始值并转换为归一化值
        norm = (float(raw) - self._axis_zero[idx]) * self._axis_scale[idx]  # 减基准并缩放
        if abs(norm) < self._axis_thres[idx]:  # 小于死区
            norm = 0.0  # 置零
        self._axis_values[idx] = max(-1.0, min(1.0, norm))  # 裁剪到 [-1,1]

    def _toggle_gripper(self) -> None:
        # 切换夹爪状态
        self.gripper_state = not self.gripper_state  # 翻转夹爪状态
        self.action["gripper"] = [1.0 if self.gripper_state else -1.0]  # 开为 1，合为 -1

    def _update_action_from_axes(self) -> None:
        # Translation: [-ty, -tx, -tz]：按轴值计算平移并取负
        tx, ty, tz = self._axis_values[0], self._axis_values[1], self._axis_values[2]  # 取出三个平动轴值
        pos = [-ty * self.pos_sens, -tx * self.pos_sens, -tz * self.pos_sens]  # 计算平移动作（含灵敏度与符号）

        # Rotation: roll, pitch, yaw = [-ry, -rx, -rz]：按轴值计算旋转并取负
        rx, ry, rz = self._axis_values[3], self._axis_values[4], self._axis_values[5]  # 取出三个旋转轴值
        rot = [(-ry) * self.rot_sens, (-rx) * self.rot_sens, (-rz) * self.rot_sens]  # 计算旋转动作（含灵敏度与符号）

        self.action["pose"][:3] = pos  # 写入平移部分
        self.action["pose"][3:] = rot  # 写入旋转部分
