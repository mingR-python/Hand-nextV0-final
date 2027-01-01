"""Manus glove streaming client (WebSocket).

This module provides a small helper to receive joint positions streamed over a
WebSocket connection (typically from an external Manus service) and expose them
as a numpy array.

The websockets dependency is optional; it is only required if you actually
instantiate ManusGeort.
"""
# 中文释义：Manus 手套流式客户端（WebSocket）。本模块提供一个小助手，
# 通过 WebSocket 连接接收（通常来自外部 Manus 服务的）关节位置流并将其暴露为 numpy 数组。
# websockets 依赖是可选的，只有实际实例化 ManusGeort 时才需要。

from __future__ import annotations  # 启用延迟注解求值

import asyncio  # 异步 I/O 库，用于运行事件循环
import json  # JSON 解析，用于解码收到的消息
import threading  # 线程模块，用于在后台线程运行事件循环

import numpy as np  # 数值计算库

SAPIEN_TO_DEX = np.array(  # 定义 SAPIEN 手关节顺序到 Dex 手关节顺序的索引映射数组
    [  # 开始索引列表
        0,  # 食指第 0 关节索引
        4,  # 中指第 0 关节索引
        8,  # 无名指第 0 关节索引
        12,  # ffj0, mfj0, rfj0, thj0：各手指第 0 关节的 SAPIEN 索引
        1,  # 食指第 1 关节索引
        5,  # 中指第 1 关节索引
        9,  # 无名指第 1 关节索引
        13,  # ffj1, mfj1, rfj1, thj1：各手指第 1 关节的 SAPIEN 索引
        2,  # 食指第 2 关节索引
        6,  # 中指第 2 关节索引
        10,  # 无名指第 2 关节索引
        14,  # ffj2, mfj2, rfj2, thj2：各手指第 2 关节的 SAPIEN 索引
        3,  # 食指第 3 关节索引
        7,  # 中指第 3 关节索引
        11,  # 无名指第 3 关节索引
        15,  # ffj3, mfj3, rfj3, thj3：各手指第 3 关节的 SAPIEN 索引
    ],  # 结束索引列表
    dtype=int,  # 元素类型为整数
)  # 结束重映射数组构造


class ManusGeort:  # Manus 手套流式客户端
    def __init__(  # 初始化客户端
        self,  # 实例自身
        url: str,  # WebSocket 服务地址
        expected_dim: int,  # 期望的关节维度
        reconnect_sec: float = 0.5,  # 断线重连间隔（秒）
        to_dex: np.array = SAPIEN_TO_DEX,  # SAPIEN 到 Dex 的关节索引映射
    ):  # 结束初始化签名
        # 初始化：WebSocket 地址、期望关节维度、重连间隔、SAPIEN->Dex 重映射表
        try:  # 尝试导入 websockets 依赖
            import websockets  # noqa: F401
        except Exception as e:  # pragma: no cover
            raise RuntimeError(  # 导入失败则抛错并给出安装提示
                "ManusGeort requires 'websockets' (pip install websockets).",  # 安装提示信息
            ) from e  # 保留原异常作为原因

        self.url = url  # 保存 WebSocket 服务地址
        self.expected_dim = int(expected_dim)  # 期望的关节维度（转 int）
        self.reconnect_sec = float(reconnect_sec)  # 断线重连间隔（秒，转 float）
        self.latest = None  # 最近一次收到的关节数据，初始为 None
        self._stop = False  # 停止标志，初始为 False
        self._loop = asyncio.new_event_loop()  # 新建一个事件循环供后台线程使用
        self._thr = threading.Thread(target=self._run_loop, daemon=True)  # 创建守护线程运行事件循环
        self._thr.start()  # 启动后台线程
        self.to_dex = to_dex  # 保存 SAPIEN->Dex 关节索引映射
        self.remap = len(to_dex) == expected_dim  # 当映射表长度等于期望维度时才启用重映射

    def _run_loop(self):  # 后台线程入口
        # 后台线程入口：把新建事件循环设为当前线程事件循环并运行消费者协程
        asyncio.set_event_loop(self._loop)  # 设置当前线程使用的事件循环
        self._loop.run_until_complete(self._consumer())  # 运行消费者协程直到结束

    async def _consumer(self):  # 异步消费者协程
        # 异步消费者：循环连接 WebSocket 并消费消息
        import websockets  # 在这里导入，仅当实际使用时才需要该依赖

        while not self._stop:  # 未收到停止信号则持续重连
            try:  # 尝试建立连接并消费
                async with websockets.connect(  # 建立 WebSocket 连接
                    self.url,  # 目标服务地址
                    ping_interval=20,  # 每 20 秒发送一次心跳 ping
                    ping_timeout=20,  # ping 超时 20 秒
                    max_queue=1,  # 接收队列最大长度为 1（只保留最新消息）
                ) as ws:  # 进入连接上下文
                    # optional: read and ignore meta/hello：可选，读取并忽略元信息/握手消息
                    async for msg in ws:  # 逐条读取收到的消息
                        try:  # 尝试解析每条消息
                            obj = json.loads(msg)  # 解析 JSON 消息
                            if obj.get("type") == "qpos":  # 若消息类型为 qpos（关节位置）
                                q = obj.get("qpos", [])  # 取出 qpos 字段
                                if isinstance(q, list):  # 若为列表
                                    self.latest = q  # 更新最新关节数据
                        except Exception:  # 解析异常则忽略该条消息
                            pass  # 忽略该条消息
            except Exception:  # 连接或消费异常
                await asyncio.sleep(self.reconnect_sec)  # 等待重连间隔后重试

    def get(self) -> np.ndarray:  # 获取最新关节位置
        # 返回最新关节位置（不足/超出期望维度时做填充或截断）
        if self.latest is None:  # 尚未收到数据
            return np.zeros(self.expected_dim, dtype=np.float32)  # 返回全零数组
        q = np.asarray(self.latest, dtype=np.float32).reshape(-1)  # 转为一维浮点数组
        if q.size < self.expected_dim:  # 维度不足时
            q = np.pad(q, (0, self.expected_dim - q.size))  # 末尾补零到期望维度
        elif q.size > self.expected_dim:  # 维度超出时
            q = q[: self.expected_dim]  # 截断到期望维度
        return q  # 返回处理后的数组

    def close(self):  # 关闭客户端
        # 关闭：设置停止标志并停止事件循环
        self._stop = True  # 置停止标志
        try:  # 尝试线程安全地停止事件循环
            self._loop.call_soon_threadsafe(self._loop.stop)  # 从其他线程调度 loop.stop
        except Exception:  # 忽略停止过程中的异常
            pass  # 忽略关闭异常

    def get_action(self):  # 获取 Dex 顺序动作
        # 返回 Dex 顺序的动作（在 remap 启用时重映射，否则原样返回）
        q_sap = self.get()  # list/ndarray, SAPIEN order：获取 SAPIEN 顺序的关节数据
        if self.remap:  # 若启用重映射
            q_dex = self._remap_sapien_to_dex(q_sap)  # (16,)：按索引映射到 Dex 顺序
            return q_dex  # 返回 Dex 顺序数据
        return q_sap  # 否则返回 SAPIEN 顺序数据

    def _remap_sapien_to_dex(self, q_sap: np.ndarray) -> np.ndarray:  # 重排为 Dex 顺序
        # 按 to_dex 索引把 SAPIEN 顺序关节重排为 Dex 顺序
        q_sap = np.asarray(q_sap, dtype=np.float32).reshape(-1)  # 转为一维浮点数组
        if q_sap.size < len(self.to_dex):  # 数据维度不足时
            # if the stream hiccups, pad to 16 first：若数据流抖动缺帧，先补齐到 16 维
            q_sap = np.pad(q_sap, (0, len(self.to_dex) - q_sap.size))  # 补零到映射表长度
        q_sap = q_sap[: len(self.to_dex)]  # 截断到映射表长度
        q_dex = q_sap[self.to_dex]  # 按映射索引重排
        return q_dex  # 返回重排后的数组
