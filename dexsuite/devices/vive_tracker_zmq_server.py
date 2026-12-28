from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import contextlib  # 上下文管理器工具，用于静默抑制异常
import time  # 时间模块，用于限速与状态更新时间

from .vive_tracker_zmq import ViveTrackerZMQServer  # 导入追踪器 ZMQ 发布服务器


# 解析命令行参数
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(  # 创建参数解析器
        description="Publish SteamVR Vive tracker pose over ZMQ.",  # 程序描述
    )  # 解析器构造结束
    parser.add_argument(  # 添加 --bind 参数
        "--bind",  # 参数名
        default="tcp://*:5559",  # 默认绑定地址
        help="ZMQ PUB bind endpoint.",  # 帮助说明
    )  # 参数定义结束
    parser.add_argument(  # 添加 --topic 参数
        "--topic",  # 参数名
        default="vive.tracker",  # 默认 ZMQ 主题
        help="ZMQ topic used for tracker snapshots.",  # 帮助说明
    )  # 参数定义结束
    parser.add_argument(  # 添加 --side 参数
        "--side",  # 参数名
        default="center",  # 默认居中
        help="Tracker role label to publish when not using --publish-all.",  # 帮助说明
    )  # 参数定义结束
    parser.add_argument(  # 添加 --tracker-id 参数
        "--tracker-id",  # 参数名
        default="tracker_1",  # 默认追踪器名
        help="Fallback OpenVR tracker name or serial.",  # 帮助说明
    )  # 参数定义结束
    parser.add_argument(  # 添加 --rate-hz 参数
        "--rate-hz",  # 参数名
        type=float,  # 类型为浮点
        default=120.0,  # 默认 120 Hz
        help=(  # 帮助说明开始
            "Publish rate for outbound snapshots. "  # 帮助第一行
            "Use <=0 to publish as fast as possible."  # 帮助第二行
        ),  # 帮助元组结束
    )  # 参数定义结束
    parser.add_argument(  # 添加 --publish-all 参数
        "--publish-all",  # 参数名
        action="store_true",  # 出现即设为真
        help="Publish every discovered OpenVR tracker.",  # 帮助说明
    )  # 参数定义结束
    parser.add_argument(  # 添加 --no-poll-events 参数
        "--no-poll-events",  # 参数名
        action="store_false",  # 出现即设为假
        dest="poll_events",  # 存储到 poll_events 字段
        help="Disable OpenVR event polling while publishing.",  # 帮助说明
    )  # 参数定义结束
    parser.add_argument(  # 添加 --status-every-sec 参数
        "--status-every-sec",  # 参数名
        type=float,  # 类型为浮点
        default=1.0,  # 默认 1 秒
        help="Print publisher status at this interval. Use <=0 to print only changes.",  # 帮助说明
    )  # 参数定义结束
    parser.set_defaults(poll_events=True)  # 设置 poll_events 默认值
    return parser.parse_args(argv)  # 解析并返回参数


# 程序主入口
def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)  # 解析命令行参数
    side = "" if args.side == "any" else args.side  # 任意侧时置空字符串
    period_sec = 0.0 if args.rate_hz <= 0.0 else (1.0 / float(args.rate_hz))  # 由频率计算发布周期（秒），非正频率则为 0

    server = ViveTrackerZMQServer(  # 构造追踪器 ZMQ 发布服务器
        tracker_id=args.tracker_id,  # 追踪器名
        side=side,  # 追踪器角色标签
        bind_endpoint=args.bind,  # 绑定地址
        topic=args.topic,  # ZMQ 主题
        rate_hz=args.rate_hz,  # 发布频率
        publish_all=args.publish_all,  # 是否发布全部追踪器
        poll_events=args.poll_events,  # 是否轮询 OpenVR 事件
    )  # 构造结束

    print(  # 打印启动信息
        f"Publishing Vive tracker data on {args.bind} [{args.topic}].",  # 信息内容
        flush=True,  # 立即刷新输出
    )  # 打印结束
    if args.publish_all:  # 若发布全部追踪器
        print("Publishing all discovered Vive trackers.", flush=True)  # 提示将发布全部追踪器
    else:  # 否则
        print(  # 打印发布信息
            f"Publishing side={args.side!r}, tracker_id={args.tracker_id!r}.",  # 信息内容
            flush=True,  # 立即刷新输出
        )  # 打印结束
    print("Press Ctrl+C to stop.", flush=True)  # 提示按 Ctrl+C 停止

    last_status: (  # 上一次状态（用于判断是否变化）
        tuple[  # 状态元组类型开始
            int,  # 已发布数量
            tuple[str, ...],  # 设备名元组
            tuple[tuple[str, tuple[str, ...]], ...],  # 设备->格式映射的元组
        ]  # 元组类型结束
        | None  # 可为 None
    ) = None  # 初始为 None
    last_status_t = 0.0  # 上次打印状态的时间
    try:  # 进入主循环，捕获 Ctrl+C
        while True:  # 无限循环发布
            published_count = server.publish_once()  # 发布一次并取已发布数量
            device_names = server.last_published_device_names  # 取上次发布的设备名
            device_formats = server.last_published_device_formats  # 取上次发布设备的格式
            format_status = tuple(sorted(device_formats.items()))  # 把格式映射排序为可比较元组
            now = time.time()  # 当前时间
            should_print = (  # 构造当前状态元组
                published_count,  # 已发布数量
                device_names,  # 设备名
                format_status,  # 格式信息
            ) != last_status  # 与上次状态比较
            if (  # 若到达状态打印间隔
                args.status_every_sec > 0.0  # 间隔为正
                and (now - last_status_t) >= args.status_every_sec  # 且距上次打印已超过间隔
            ):  # 条件结束
                should_print = True  # 强制打印
            if should_print:  # 需要打印时
                all_devices = tuple(sorted(server.vr.devices))  # 取得全部 OpenVR 设备名
                tracker_items = server._tracker_items()  # 取得追踪器候选列表
                publish_devices = server._publish_devices()  # 取得本次要发布的设备
                print(  # 打印调试信息
                    "[VIVE-TRACKER-ZMQ][debug] "  # 调试前缀
                    f"all_openvr_devices={all_devices} "  # 全部设备名
                    f"tracker_candidates={[name for name, _ in tracker_items]} "  # 追踪器候选名
                    f"selected_publish_names={tuple(sorted(publish_devices))}",  # 选中的发布名
                    flush=True,  # 立即刷新输出
                )  # 打印结束
                for name, dev in tracker_items:  # 遍历追踪器候选
                    published_as = next(  # 查找该设备被发布为什么名字
                        (  # 生成器开始
                            pub_name  # 候选发布名
                            for pub_name, pub_dev in publish_devices.items()  # 遍历发布映射
                            if pub_dev is dev  # 匹配同一设备对象
                        ),  # 生成器表达式结束
                        None,  # 找不到时返回 None
                    )  # 赋值结束
                    try:  # 尝试读取序列号
                        serial = getattr(dev, "get_serial", lambda: name)()  # 读取序列号（无方法则用名字）
                    except Exception as exc:  # 捕获异常
                        serial = f"<serial error: {exc}>"  # 记录序列号错误
                    try:  # 尝试读取位姿
                        pose = dev.get_pose_quaternion()  # 读取四元数位姿
                    except Exception as exc:  # 捕获异常
                        pose = f"<pose error: {exc}>"  # 记录位姿错误
                    try:  # 尝试读取按键
                        buttons = dev.get_controller_inputs() or {}  # 读取控制器输入
                    except Exception as exc:  # 捕获异常
                        buttons = f"<buttons error: {exc}>"  # 记录按键错误
                    print(  # 打印该追踪器调试信息
                        "[VIVE-TRACKER-ZMQ][debug] "  # 调试前缀
                        f"tracker={name!r} published_as={published_as!r} "  # 名字与发布名
                        f"class={getattr(dev, 'device_class', None)!r} "  # 设备类与索引
                        f"index={getattr(dev, 'index', None)!r} "  # 索引
                        f"serial={serial!r} pose={pose!r} buttons={buttons!r}",  # 序列号、位姿与按键
                        flush=True,  # 立即刷新输出
                    )  # 打印结束
                if published_count > 0:  # 若有已发布设备
                    device_labels = [  # 构造设备标签列表
                        f"{name}({','.join(device_formats.get(name, ())) or 'empty'})"  # 设备名加格式标签
                        for name in device_names  # 遍历设备名
                    ]  # 列表推导结束
                    print(  # 打印发布状态
                        f"[VIVE-TRACKER-ZMQ] Publishing {published_count} "  # 状态信息
                        "tracker(s): " + ", ".join(device_labels),  # 拼接设备标签
                        flush=True,  # 立即刷新输出
                    )  # 打印结束
                else:  # 否则无设备
                    print(  # 打印暂无有效位姿
                        "[VIVE-TRACKER-ZMQ] No valid tracker pose available yet.",  # 信息内容
                        flush=True,  # 立即刷新输出
                    )  # 打印结束
                last_status = (published_count, device_names, format_status)  # 记录本次状态
                last_status_t = now  # 记录打印时间
            if period_sec > 0.0:  # 若有限速周期
                time.sleep(period_sec)  # 睡眠一个周期
    except KeyboardInterrupt:  # 捕获 Ctrl+C
        print("\nStopping Vive tracker ZMQ server...", flush=True)  # 打印停止信息
    finally:  # 无论如何都执行清理
        with contextlib.suppress(Exception):  # 静默忽略关闭异常
            server.close()  # 关闭服务器


if __name__ == "__main__":  # 脚本直接运行时
    main()  # 调用主入口
