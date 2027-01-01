from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import contextlib  # 上下文管理器工具，用于静默抑制异常
import time  # 时间模块，用于限速

from .survive_utils import survive_context  # 导入 libsurvive 设备上下文
from .tracker_zmq import tracker_zmq_publisher  # 导入 ZMQ 快照发布器


# 判断设备名是否应被跳过（头显/基站等）
def _is_publishable_device(name: str) -> bool:
    label = name.lower()  # 设备名转小写
    if any(token in label for token in ("hmd", "lighthouse", "base")):  # 若名字含头显/基站关键词
        return False  # 不发布
    if label.startswith(("lh0", "lh1", "lh2", "lhb")):  # 若名字以基站编号开头
        return False  # 不发布
    return True  # 其余可发布


# 解析命令行参数
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(  # 创建参数解析器
        description="Read Lighthouse device state via pysurvive and publish it over ZMQ.",  # 程序描述
    )  # 解析器构造结束
    parser.add_argument(  # 添加 --bind 参数
        "--bind",  # 参数名
        default="tcp://*:5558",  # 默认绑定地址
        help="ZMQ PUB bind endpoint.",  # 帮助说明
    )  # 参数定义结束
    parser.add_argument(  # 添加 --topic 参数
        "--topic",  # 参数名
        default="lighthouse.poses",  # 默认 ZMQ 主题
        help="ZMQ topic used for device snapshots.",  # 帮助说明
    )  # 参数定义结束
    parser.add_argument(  # 添加 --rate-hz 参数
        "--rate-hz",  # 参数名
        type=float,  # 类型为浮点
        default=120.0,  # 默认 120 Hz
        help="Publish rate for outbound snapshots.",  # 帮助说明
    )  # 参数定义结束
    parser.add_argument(  # 添加 --discovery-timeout-sec 参数
        "--discovery-timeout-sec",  # 参数名
        type=float,  # 类型为浮点
        default=3.0,  # 默认等待 3 秒
        help="How long to wait for initial libsurvive object discovery.",  # 帮助说明
    )  # 参数定义结束
    return parser.parse_args()  # 解析并返回参数


# 程序主入口
def main() -> None:
    args = _parse_args()  # 解析命令行参数
    period_sec = 0.0 if args.rate_hz <= 0.0 else (1.0 / float(args.rate_hz))  # 由频率计算发布周期（秒），非正频率则为 0
    last_status: tuple[int, tuple[str, ...]] | None = None  # 上一次状态（数量与设备名）
    debug_dumped = False  # 是否已输出过调试信息

    vr = survive_context(discovery_timeout_sec=args.discovery_timeout_sec)  # 创建 libsurvive 设备上下文
    publisher = tracker_zmq_publisher(  # 创建 ZMQ 快照发布器
        bind_endpoint=args.bind,  # 绑定地址
        topic=args.topic,  # ZMQ 主题
    )  # 构造结束

    print(  # 打印所用后端信息
        f"Using libsurvive backend: {getattr(vr, '_backend', 'unknown')}.",  # 后端名
        flush=True,  # 立即刷新输出
    )  # 打印结束
    print(  # 打印发布信息
        f"Publishing Lighthouse device data on {args.bind} [{args.topic}].", flush=True  # 信息内容
    )  # 打印结束
    print("Press Ctrl+C to stop.", flush=True)  # 提示按 Ctrl+C 停止

    try:  # 进入主循环，捕获 Ctrl+C
        while True:  # 无限循环发布
            with vr._device_lock:  # 加设备锁，安全读取设备表
                devices = {  # 过滤出可发布设备
                    name: dev  # 设备名 -> 设备对象
                    for name, dev in vr.devices.items()  # 遍历已发现设备
                    if _is_publishable_device(str(name))  # 只保留可发布设备
                }  # 字典推导结束
            published_count = publisher.publish_snapshot(devices)  # 发布一次并取已发布数量
            device_names = tuple(sorted(str(name) for name in devices))  # 排序后的设备名元组
            status = (published_count, device_names)  # 当前状态
            if status != last_status:  # 若状态变化
                if published_count > 0:  # 若有已发布设备
                    print(  # 打印发布状态
                        f"[PUBLISHER] Publishing {published_count} device(s): "  # 状态信息
                        + ", ".join(device_names),  # 拼接设备名
                        flush=True,  # 立即刷新输出
                    )  # 打印结束
                else:  # 否则无有效位姿
                    if device_names:  # 若已发现设备
                        print(  # 打印已发现但暂无位姿
                            "[PUBLISHER] Discovered devices but no valid poses yet: "  # 信息内容
                            + ", ".join(device_names),  # 拼接设备名
                            flush=True,  # 立即刷新输出
                        )  # 打印结束
                        if not debug_dumped:  # 若尚未输出过调试信息
                            for name, dev in devices.items():  # 遍历设备
                                if str(name).startswith("LH"):  # 跳过基站设备
                                    continue  # 继续下一个
                                raw_obj = getattr(dev, "raw_object", None)  # 取原始对象
                                pose_obj = None  # 位姿对象初始为 None
                                if raw_obj is not None:  # 若存在原始对象
                                    pose_attr = getattr(raw_obj, "Pose", None)  # 取 Pose 属性
                                    if callable(pose_attr):  # 若 Pose 可调用
                                        with contextlib.suppress(Exception):  # 静默忽略调用异常
                                            pose_obj = pose_attr()  # 调用取得位姿对象
                                    elif pose_attr is not None:  # 否则若 Pose 非空
                                        pose_obj = pose_attr  # 直接使用
                                print(  # 打印调试信息
                                    "[PUBLISHER][DEBUG] "  # 调试前缀
                                    f"{name}: raw_type={type(raw_obj).__name__}, "  # 设备名与原始类型
                                    f"pose_type={type(pose_obj).__name__}, "  # 位姿类型
                                    f"pose_repr={repr(pose_obj)}",  # 位姿表示
                                    flush=True,  # 立即刷新输出
                                )  # 打印结束
                            debug_dumped = True  # 标记已输出调试信息
                    else:  # 否则一条设备都没发现
                        print(  # 打印暂无数据
                            "[PUBLISHER] No valid Lighthouse device data available yet.",  # 信息内容
                            flush=True,  # 立即刷新输出
                        )  # 打印结束
                last_status = status  # 记录本次状态
            if period_sec > 0.0:  # 若有限速周期
                time.sleep(period_sec)  # 睡眠一个周期
    except KeyboardInterrupt:  # 捕获 Ctrl+C
        print("\nStopping publisher...", flush=True)  # 打印停止信息
    finally:  # 无论如何都执行清理
        with contextlib.suppress(Exception):  # 静默忽略关闭发布器异常
            publisher.close()  # 关闭发布器
        with contextlib.suppress(Exception):  # 静默忽略关闭上下文异常
            vr.close()  # 关闭设备上下文


if __name__ == "__main__":  # 脚本直接运行时
    main()  # 调用主入口
