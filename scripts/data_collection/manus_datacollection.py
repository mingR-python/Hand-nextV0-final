"""Collect LeRobot episodes with Vive Tracker ZMQ and Manus hand input.

This script initializes a single-arm task, captures arm pose input from a
remote Vive Tracker ZMQ stream, reads Manus hand qpos over WebSocket, and saves
successful episodes with LeRobotLogger.

Key Controls:
- Vive Tracker: Controls the end-effector pose.
- Manus/GeoRT WebSocket stream: Controls the Allegro hand joints.
- Keyboard reset: Pressing the reset key drops the current trajectory and
    resets the environment without saving.

Episode Logic:
- Only episodes marked with 'success' are saved.
- Failed, terminated, or truncated episodes are dropped.
- A KeyboardInterrupt (Ctrl+C) will stop the script and finalize the
    dataset, discarding any in-progress (partial) episode.
"""  # 模块文档字符串：用 ZMQ 追踪器控制机械臂、Manus 手套输入控制手部，采集 LeRobot 片段；仅保存成功片段，失败/中断丢弃

import argparse  # 导入命令行参数解析模块
import contextlib  # 导入上下文管理工具：用于忽略清理时的异常
import time  # 导入时间模块：用于调试输出计时
from datetime import datetime  # 导入 datetime：用于生成时间戳目录名
from pathlib import Path  # 导入 Path：用于路径操作

import numpy as np  # 导入 NumPy：用于数组计算
import torch  # 导入 PyTorch：用于张量计算

import dexsuite as ds  # 导入 DexSuite 库并简写为 ds：用于创建仿真环境
from dexsuite.devices import ZMQViveTracker  # 导入 ZMQ 追踪器客户端：读取机械臂位姿输入
from dexsuite.devices.external_reset_helper import ExternalResetHelper  # 导入外部复位助手：处理键盘复位事件
from dexsuite.devices.manus_geort import ManusGeort  # 导入 Manus 手套客户端：读取手部关节角度
from dexsuite.utils.lerobot_logger import LeRobotLogger  # 导入 LeRobot 记录器：保存采集数据

CTRL_HZ = 20  # 仿真控制频率（Hz）
DEFAULT_TRACKER_ENDPOINT = "tcp://127.0.0.1:5559"  # 默认追踪器 ZMQ 端点地址
DEFAULT_TRACKER_TOPIC = "vive.tracker"  # 默认追踪器 ZMQ 订阅主题
DEFAULT_TRACKER_ID = "tracker_1"  # 默认追踪器 ID
DEFAULT_TRACKER_SIDE = "center"  # 默认追踪器角色标签（居中）
DEFAULT_TRACKER_DISCOVERY_TIMEOUT_SEC = 3.0  # 默认追踪器初始样本发现超时（秒）
DEFAULT_MANUS_URL = "ws://127.0.0.1:8767"  # 默认 Manus 手套 WebSocket 地址
DEFAULT_MANIPULATOR = "ur5"  # 默认机械臂型号
DEFAULT_END_EFFECTOR = "allegro"  # 默认末端执行器/手爪型号
DEFAULT_DATASET_ROOT = "collected_dataset"  # 默认数据集根目录
DEFAULT_DEBUG_EVERY_SEC = -1.0  # 默认调试输出间隔（秒），负值表示禁用


def get_device() -> torch.device:  # 定义获取 torch 计算设备的函数
    """Determine the torch device used for action tensors.

    Returns:
        The CUDA device when available, otherwise the CPU device.
    """  # 函数文档字符串：确定动作张量所用的 torch 设备（优先 CUDA，否则 CPU）
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 若 CUDA 可用则返回 cuda 设备，否则返回 cpu 设备


def _as_bool(val) -> bool:  # 定义将任意值转换为布尔值的辅助函数
    """Convert a tensor-like or scalar value to a Python boolean.

    Args:
        val: Value to convert. Supports scalar tensors, arrays, booleans, and
            integers.

    Returns:
        The Python boolean representation of ``val``.
    """  # 函数文档字符串：把类张量或标量值转换为 Python 布尔值
    if hasattr(val, "item"):  # 若该值带 .item() 方法（张量/数组标量）
        return bool(val.item())  # 则取出其标量值再转布尔
    return bool(val)  # 否则直接转布尔


def _safe_path_part(value: str) -> str:  # 定义清洗路径片段值的辅助函数
    """Sanitize a value so it can be used as one component of a path.

    Args:
        value: Raw value to include in a generated dataset path.

    Returns:
        A non-empty string containing only alphanumeric characters, dashes, and
        underscores.
    """  # 函数文档字符串：清洗数值使其可作为路径的一个组成部分
    text = str(value).strip()  # 转为字符串并去除首尾空白
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text)  # 仅保留字母数字、横杠和下划线，其余替换为下划线
    return safe.strip("_") or "unnamed"  # 去除首尾下划线；若结果为空则返回 "unnamed"


def _collection_dataset_dir(  # 定义构建采集输出目录路径的函数
    dataset_root: str | Path,  # 数据集根目录
    task: str,  # DexSuite 任务名
    manipulator: str,  # 机械臂型号名
    end_effector: str,  # 末端执行器/手爪型号名
) -> Path:  # 返回 Path 对象
    """Build the timestamped output directory for a collection run.

    Args:
        dataset_root: Root directory under which datasets are stored.
        task: DexSuite task name.
        manipulator: Manipulator model name.
        end_effector: End-effector or gripper model name.

    Returns:
        Path to the run-specific dataset directory.
    """  # 函数文档字符串：构建本次采集运行带时间戳的输出目录
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")  # 生成当前时间戳字符串（年月日_时分秒）
    task_name = _safe_path_part(task)  # 清洗任务名
    manip_name = _safe_path_part(manipulator)  # 清洗机械臂名
    ee_name = _safe_path_part(end_effector)  # 清洗末端执行器名
    dataset_name = f"{task_name}_{manip_name}_{ee_name}_{timestamp}"  # 拼接数据集目录名
    return Path(dataset_root) / task_name / dataset_name  # 返回根目录/任务名/数据集名组成的完整路径


def _flat_obs_tensor(obs: dict, *keys: str) -> torch.Tensor | None:  # 定义读取嵌套观测并展平为 CPU 张量的函数
    """Read a nested observation value as a flattened CPU float tensor.

    Args:
        obs: Observation dictionary returned by the environment.
        *keys: Nested keys to traverse before converting the value.

    Returns:
        A flattened ``torch.float32`` CPU tensor when the key path exists and
        can be converted, otherwise ``None``.
    """  # 函数文档字符串：按嵌套键读取观测值并转为展平的 float32 CPU 张量，失败返回 None
    value = obs  # 从根观测字典开始
    try:  # 尝试逐层取值
        for key in keys:  # 遍历每一层键
            value = value[key]  # 逐层索引取值
    except (KeyError, TypeError):  # 若键不存在或类型不支持索引
        return None  # 返回 None
    if torch.is_tensor(value):  # 若值已经是张量
        return value.detach().float().reshape(-1).cpu()  # 分离、转 float、展平并移到 CPU 后返回
    try:  # 尝试把非张量转为张量
        return torch.as_tensor(value, dtype=torch.float32).reshape(-1).cpu()  # 转为 float32 张量并展平移到 CPU
    except (TypeError, ValueError):  # 若无法转换
        return None  # 返回 None


def _fmt_vec3(value: torch.Tensor | np.ndarray | None) -> str:  # 定义格式化三维向量的调试输出函数
    """Format a vector-like value for compact debug logging.

    Args:
        value: Tensor or array with at least three elements, or ``None``.

    Returns:
        A ``(+x,+y,+z)`` string when available, otherwise ``"(none)"``.
    """  # 函数文档字符串：把向量格式化为紧凑的调试字符串
    if value is None or len(value) < 3:  # 若值为空或长度不足 3
        return "(none)"  # 返回 "(none)"
    return f"({float(value[0]):+.3f},{float(value[1]):+.3f},{float(value[2]):+.3f})"  # 返回带符号的 (+x,+y,+z) 字符串


def _fmt_delta(value: float | None) -> str:  # 定义格式化可选标量差值的函数
    """Format an optional scalar delta for debug logging.

    Args:
        value: Scalar delta value, or ``None`` when no previous sample exists.

    Returns:
        A four-decimal string for real values, otherwise ``"none"``.
    """  # 函数文档字符串：格式化可选标量差值，无值时返回 "none"
    return "none" if value is None else f"{value:.4f}"  # 值为 None 返回 "none"，否则保留四位小数


def main(  # 定义主函数（参数仅能按关键字传入）
    *,  # 后续参数仅能按关键字传入
    task: str = "pick_place_fruit",  # 任务名，默认 pick_place_fruit
    manipulator: str = DEFAULT_MANIPULATOR,  # 机械臂型号
    end_effector: str = DEFAULT_END_EFFECTOR,  # 末端执行器/手爪型号
    dataset_root: str = DEFAULT_DATASET_ROOT,  # 数据集根目录
    tracker_endpoint: str = DEFAULT_TRACKER_ENDPOINT,  # 追踪器 ZMQ 端点
    tracker_topic: str = DEFAULT_TRACKER_TOPIC,  # 追踪器 ZMQ 主题
    tracker_id: str = DEFAULT_TRACKER_ID,  # 追踪器 ID
    tracker_side: str = DEFAULT_TRACKER_SIDE,  # 追踪器角色标签
    tracker_discovery_timeout_sec: float = DEFAULT_TRACKER_DISCOVERY_TIMEOUT_SEC,  # 追踪器发现超时（秒）
    manus_url: str = DEFAULT_MANUS_URL,  # Manus 手套 WebSocket 地址
    debug_every_sec: float = DEFAULT_DEBUG_EVERY_SEC,  # 调试输出间隔（秒）
):
    """Run Manus hand data collection with a ZMQ-backed Vive tracker.

    Args:
        task: DexSuite task name to instantiate.
        manipulator: Manipulator model used by the single-arm robot.
        end_effector: End-effector or gripper model used by the robot.
        dataset_root: Root directory for saved LeRobot datasets.
        tracker_endpoint: ZMQ endpoint serving Vive tracker pose samples.
        tracker_topic: ZMQ topic to subscribe to for tracker data.
        tracker_id: Remote tracker name or serial to select.
        tracker_side: Tracker role label used by the tracker client.
        tracker_discovery_timeout_sec: Seconds to wait for initial tracker
            samples during client setup.
        manus_url: Manus/GeoRT WebSocket URL serving hand qpos samples.
        debug_every_sec: Interval for diagnostic logging. Values less than or
            equal to zero disable periodic debug output.
    """  # 函数文档字符串：运行带 ZMQ 追踪器的 Manus 手部数据采集
    env = ds.make(  # 创建 DexSuite 仿真环境
        task,  # 任务名
        sim=ds.options.SimOptions(control_hz=20),  # 仿真控制频率 20 Hz
        robot=ds.options.RobotOptions(  # 机器人配置
            single=ds.options.ArmOptions(  # 单臂配置
                manipulator=manipulator,  # 机械臂型号
                gripper=end_effector,  # 手爪型号
                manipulator_controller=ds.options.ControllerOptions(  # 机械臂控制器
                    name="osc_pose_abs_quat",  # 控制器名：绝对四元数位姿 OSC
                ),
                gripper_controller=ds.options.ControllerOptions(  # 手爪控制器
                    name="joint_position",  # 控制器名：关节位置
                    config={"normalized": False},  # 不使用归一化
                ),
            ),
        ),
        cameras=["front", "wrist"],  # 相机：前视与腕部
        render_mode="human",  # 人类可视渲染
    )
    gripper_dim = int(env.robot.hand_ctrl.action_space().shape[0])  # 读取手爪动作空间维度
    dataset_dir = _collection_dataset_dir(  # 构建数据集输出目录
        dataset_root,  # 根目录
        task,  # 任务名
        manipulator,  # 机械臂名
        end_effector,  # 末端执行器名
    )
    print(f"Saving collected dataset to {dataset_dir}", flush=True)  # 打印数据集保存路径并立即刷新

    # Tracker input  # 追踪器输入部分
    print(  # 打印连接信息
        "Connecting ZMQ Vive Tracker to "
        f"{tracker_endpoint} [{tracker_topic}] "
        f"tracker_id={tracker_id!r} side={tracker_side!r}.",
        flush=True,
    )
    vt = ZMQViveTracker(  # 创建 ZMQ 追踪器客户端
        tracker_id=tracker_id,  # 追踪器 ID
        side=tracker_side,  # 追踪器角色
        endpoint=tracker_endpoint,  # 端点
        topic=tracker_topic,  # 主题
        discovery_timeout_sec=tracker_discovery_timeout_sec,  # 发现超时
    )
    print(f"Vive Tracker ZMQ status: {vt.bridge_status_text()}", flush=True)  # 打印追踪器桥接状态
    manus = ManusGeort(url=manus_url, expected_dim=gripper_dim)  # 创建 Manus 手套客户端
    logger = LeRobotLogger(task=task, env=env, dataset_dir=dataset_dir)  # 创建 LeRobot 记录器
    print(env.robot._layout, flush=True)  # 打印机器人布局信息

    trigger_keys = {"r": vt.recalibrate, "d": None, "k": None}   # k: save the attempt now (play data)  # 按键映射：r 重标定，d 复位，k 立即保存（回放数据）
    ext_reset = ExternalResetHelper(trigger_keys)  # 创建外部复位助手并绑定按键

    def get_gripper_action():  # 定义获取手爪动作的内部函数
        """Return the latest Manus hand command in DexSuite action order.

        Returns:
            The current hand action vector sized for the configured gripper.
        """  # 函数文档字符串：按 DexSuite 动作顺序返回最新的 Manus 手部指令
        return manus.get_action()  # 返回 Manus 客户端的最新动作

    obs, info = env.reset()  # 重置环境获取初始观测
    dev = get_device()  # 获取计算设备
    count = 0  # 成功片段计数器
    last_debug_t = 0.0  # 上次调试输出时间戳
    debug_last_raw_tracker_pos = None  # 上次原始追踪器位置（用于计算增量）
    debug_last_grip_cmd = None  # 上次手爪指令
    debug_last_tcp_pos = None  # 上次工具中心点位置
    debug_last_grip_qpos = None  # 上次手爪关节位置
    try:  # 外层 try 保证最终清理
        try:  # 内层 try 捕获键盘中断
            while True:  # 主循环：持续采集
                if ext_reset.key_pressed() == "d":  # 若按下 d 键（丢弃当前轨迹）
                    wait_for_reset(ext_reset, logger)  # 等待重标定
                    obs, info = env.reset()  # 重置环境
                    continue  # 继续下一轮

                tracker_action = vt.read()  # 读取追踪器动作
                ax, ay, az, qw, qx, qy, qz = tracker_action["pose"]  # 解包位姿：位置与四元数分量
                arm = torch.tensor(  # 构造机械臂动作张量
                    [ax, ay, az, qw, qx, qy, qz],  # 位置+四元数
                    dtype=torch.float32,  # 类型 float32
                    device=dev,  # 设备
                )
                grip = torch.as_tensor(  # 构造手爪动作张量
                    get_gripper_action(),  # 手爪动作
                    dtype=torch.float32,  # 类型 float32
                    device=dev,  # 设备
                )
                action_tensor = torch.cat([arm, grip], dim=0)  # 沿第 0 维拼接机械臂与手爪动作

                with torch.no_grad():  # 关闭梯度计算
                    next_obs, reward, terminated, truncated, info = env.step(  # 执行一步仿真
                        action_tensor,  # 动作张量
                    )
                logger.add_step_pre(  # 记录该步数据
                    obs_before=obs,  # 步骤前观测
                    action=action_tensor,  # 动作
                    reward=reward,  # 奖励
                    terminated=terminated,  # 是否终止
                    truncated=truncated,  # 是否截断
                    info=info,  # 信息
                )
                success = bool(info.get("success", False))  # 读取成功标志

                is_done = bool(terminated) or bool(truncated)  # 判断该回合是否结束
                now = time.time()  # 记录当前时间
                if debug_every_sec > 0.0 and (now - last_debug_t) >= debug_every_sec:  # 若启用调试且到达输出间隔
                    needs_reset = bool(info.get("needs_reset", False))  # 读取是否需要复位标志

                    raw_tracker_pose = None  # 初始化原始追踪器位置为 None
                    tracker_status = {}  # 初始化追踪器状态字典
                    pose_status = getattr(  # 获取追踪器底层设备的 pose_status 属性
                        getattr(vt, "dev", None),  # 追踪器底层设备对象（可能不存在）
                        "pose_status",  # 属性名
                        None,  # 默认 None
                    )
                    if callable(pose_status):  # 若该属性可调用
                        tracker_status = pose_status()  # 调用以获取状态字典
                    get_raw_pose = getattr(  # 获取追踪器底层设备的 get_pose_quaternion 属性
                        getattr(vt, "dev", None),  # 追踪器底层设备对象（可能不存在）
                        "get_pose_quaternion",  # 属性名
                        None,  # 默认 None
                    )
                    if callable(get_raw_pose):  # 若该属性可调用
                        raw_pose = get_raw_pose()  # 调用获取原始位姿
                        if raw_pose is not None:  # 若返回非空
                            raw_tracker_pose = np.asarray(  # 转为 NumPy 数组
                                raw_pose[:3],  # 只取前三个位置分量
                                dtype=np.float32,  # 类型 float32
                            )
                    raw_tracker_delta = (  # 计算原始追踪器位置增量
                        None  # 默认 None
                        if raw_tracker_pose is None
                        or debug_last_raw_tracker_pos is None  # 若缺少本次或上次位置则为 None
                        else float(  # 否则计算距离
                            np.linalg.norm(  # 求向量范数
                                raw_tracker_pose - debug_last_raw_tracker_pos,  # 本次与上次位置之差
                            ),
                        )
                    )

                    grip_cmd = grip.detach().float().reshape(-1).cpu()  # 分离手爪指令并展平到 CPU
                    grip_delta = (  # 计算手爪指令增量
                        None  # 默认 None
                        if debug_last_grip_cmd is None  # 若无上次指令
                        else float(torch.linalg.norm(grip_cmd - debug_last_grip_cmd))  # 否则计算范数
                    )

                    obs_tcp_pos = _flat_obs_tensor(  # 读取观测中的工具中心点位置
                        next_obs,  # 观测
                        "state",  # 第一层键
                        "gripper",  # 第二层键
                        "tcp_pos",  # 第三层键
                    )
                    if obs_tcp_pos is not None:  # 若读取成功
                        obs_tcp_pos = obs_tcp_pos[:3]  # 只取前三个分量
                    obs_grip_qpos = _flat_obs_tensor(  # 读取观测中的手爪关节位置
                        next_obs,  # 观测
                        "state",  # 第一层键
                        "gripper",  # 第二层键
                        "qpos",  # 第三层键
                    )
                    obs_tcp_delta = (  # 计算工具中心点增量
                        None  # 默认 None
                        if obs_tcp_pos is None or debug_last_tcp_pos is None  # 若缺少本次或上次值
                        else float(torch.linalg.norm(obs_tcp_pos - debug_last_tcp_pos))  # 否则计算范数
                    )
                    obs_grip_delta = (  # 计算手爪关节增量
                        None  # 默认 None
                        if obs_grip_qpos is None or debug_last_grip_qpos is None  # 若缺少本次或上次值
                        else float(  # 否则计算范数
                            torch.linalg.norm(obs_grip_qpos - debug_last_grip_qpos),  # 本次与上次关节位置之差
                        )
                    )
                    obs_grip_norm = (  # 计算手爪关节向量范数
                        None  # 默认 None
                        if obs_grip_qpos is None  # 若读取失败
                        else float(torch.linalg.norm(obs_grip_qpos))  # 否则求范数
                    )
                    tracker_age = tracker_status.get("age_sec")  # 读取追踪器样本年龄（秒）
                    tracker_age_text = (  # 格式化样本年龄文本
                        "none" if tracker_age is None else f"{float(tracker_age):.3f}s"  # 无值返回 "none"，否则保留三位小数加单位
                    )
                    print(  # 打印输入诊断信息
                        "[INPUT] "  # 前缀标签
                        f"tracker_pos=({ax:+.3f},{ay:+.3f},{az:+.3f}) "  # 追踪器位置
                        f"tracker_q=({qw:+.3f},{qx:+.3f},{qy:+.3f},{qz:+.3f}) "  # 追踪器四元数
                        f"raw_tracker_pos={_fmt_vec3(raw_tracker_pose)} "  # 原始追踪器位置
                        f"raw_tracker_delta={_fmt_delta(raw_tracker_delta)} "  # 原始追踪器位置增量
                        f"tracker_fresh={tracker_status.get('fresh', 'n/a')} "  # 追踪器是否新鲜
                        f"tracker_age={tracker_age_text} "  # 追踪器样本年龄
                        f"grip_norm={float(torch.linalg.norm(grip)):.3f} "  # 手爪指令范数
                        f"grip_delta={_fmt_delta(grip_delta)} "  # 手爪指令增量
                        f"obs_tcp={_fmt_vec3(obs_tcp_pos)} "  # 观测工具中心点
                        f"obs_tcp_delta={_fmt_delta(obs_tcp_delta)} "  # 观测工具中心点增量
                        f"obs_grip_norm={_fmt_delta(obs_grip_norm)} "  # 观测手爪关节范数
                        f"obs_grip_delta={_fmt_delta(obs_grip_delta)} "  # 观测手爪关节增量
                        f"action_norm={float(torch.linalg.norm(action_tensor)):.3f} "  # 动作向量范数
                        f"success={success} done={bool(is_done)} "  # 成功与结束标志
                        f"needs_reset={needs_reset}",  # 是否需要复位
                        flush=True,  # 立即刷新输出
                    )
                    if raw_tracker_pose is not None:  # 若本次原始位置有效
                        debug_last_raw_tracker_pos = raw_tracker_pose.copy()  # 保存副本作为下次基准
                    debug_last_grip_cmd = grip_cmd.clone()  # 保存手爪指令副本
                    if obs_tcp_pos is not None:  # 若工具中心点有效
                        debug_last_tcp_pos = obs_tcp_pos.clone()  # 保存副本
                    if obs_grip_qpos is not None:  # 若手爪关节有效
                        debug_last_grip_qpos = obs_grip_qpos.clone()  # 保存副本
                    last_debug_t = now  # 更新上次调试输出时间
                if success:  # 若本回合成功
                    print(logger.ds.episode_buffer["size"])  # 打印当前片段缓冲大小
                    count += 1  # 成功计数加 1
                    print(f"SUCCESS - saving episode {count}")  # 打印保存提示

                    logger.save_episode()  # 保存该成功片段
                    print(f"SUCCESS — saved episode {count}")  # 打印已保存提示
                    wait_for_reset(ext_reset, logger)  # 等待操作员重标定
                    obs = next_obs  # 更新当前观测

                elif is_done:  # 否则若回合结束（失败/终止/截断）
                    print("END (failure/terminated/truncated) - dropping attempt")  # 打印丢弃提示
                    # logger.clear_buffer()  # （已注释）清空记录器缓冲
                    wait_for_reset(ext_reset, logger)  # 等待重标定
                    obs = next_obs  # 更新当前观测

                else:  # 否则（继续执行中）
                    obs = next_obs  # 更新当前观测
        except KeyboardInterrupt:  # 捕获键盘中断（Ctrl+C）
            print("\nInterrupted by user. Not saving partial attempts (by design).")  # 打印中断提示（按设计不保存部分片段）

        logger.close()  # 关闭记录器
        print("Dataset finalized.")  # 打印数据集已定稿

    finally:  # 最终清理块
        with contextlib.suppress(Exception):  # 忽略可能出现的异常
            vt.close()  # 关闭追踪器客户端
        with contextlib.suppress(Exception):  # 忽略可能出现的异常
            manus.close()  # 关闭 Manus 客户端
        with contextlib.suppress(Exception):  # 忽略可能出现的异常
            ext_reset.close()  # 关闭复位助手
        env.close()  # 关闭仿真环境
        print("Environment, Vive tracker, and Manus client closed.")  # 打印环境已关闭


def wait_for_reset(reset_helper, logger):  # 定义等待操作员重新标定的函数
    """Block until the operator recalibrates from the reset pose.

    Args:
        reset_helper: External reset helper that reports keyboard-triggered
            reset and recalibration events.
        logger: LeRobot logger whose in-progress episode buffer should be
            cleared after recalibration.
    """  # 函数文档字符串：阻塞直到操作员从复位位姿完成重标定
    print("Episode: Please go back to origin position and recalibrate")  # 提示操作员回到原点并重标定
    while True:  # 无限循环等待
        out = reset_helper.key_pressed()  # 读取当前按下的按键
        if out == "r":  # 若按下 r 键
            logger.clear_buffer()  # 清空记录器缓冲
            return  # 返回，结束等待


def _parse_args() -> argparse.Namespace:  # 定义解析命令行参数的函数
    """Parse command-line arguments for Manus data collection.

    Returns:
        Parsed command-line arguments.
    """  # 函数文档字符串：解析 Manus 数据采集的命令行参数
    parser = argparse.ArgumentParser(  # 创建参数解析器
        description="Collect single-arm episodes with Vive Tracker ZMQ and Manus.",  # 程序描述
    )
    parser.add_argument(  # 添加 --task 参数
        "--task",  # 参数名
        type=str,  # 字符串类型
        default="pick_place_fruit",  # 默认值
        help="DexSuite task name.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --manipulator 参数
        "--manipulator",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_MANIPULATOR,  # 默认机械臂型号
        help="Manipulator model name to include in the env and dataset path.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --end-effector 参数
        "--end-effector",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_END_EFFECTOR,  # 默认末端执行器型号
        help="End-effector/gripper model name to include in the env and dataset path.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --dataset-root 参数
        "--dataset-root",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_DATASET_ROOT,  # 默认数据集根目录
        help="Root directory for collected datasets.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --tracker-endpoint 参数
        "--tracker-endpoint",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_TRACKER_ENDPOINT,  # 默认端点
        help="Vive tracker ZMQ endpoint, on the machine running the Vive publisher (e.g. tcp://<host>:5559).",  # 帮助信息
    )
    parser.add_argument(  # 添加 --tracker-topic 参数
        "--tracker-topic",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_TRACKER_TOPIC,  # 默认主题
        help="Vive tracker ZMQ topic to subscribe to.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --tracker-id 参数
        "--tracker-id",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_TRACKER_ID,  # 默认追踪器 ID
        help="Remote Vive tracker name or serial.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --tracker-side 参数
        "--tracker-side",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_TRACKER_SIDE,  # 默认追踪器角色
        help="Tracker role label used for metadata and selection.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --tracker-discovery-timeout-sec 参数
        "--tracker-discovery-timeout-sec",  # 参数名
        type=float,  # 浮点类型
        default=DEFAULT_TRACKER_DISCOVERY_TIMEOUT_SEC,  # 默认发现超时
        help="Seconds to wait for initial Vive tracker ZMQ samples.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --manus-url 参数
        "--manus-url",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_MANUS_URL,  # 默认 Manus 地址
        help="Manus/GeoRT qpos WebSocket URL.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --debug-every-sec 参数
        "--debug-every-sec",  # 参数名
        type=float,  # 浮点类型
        default=DEFAULT_DEBUG_EVERY_SEC,  # 默认调试间隔
        help="Print input/action diagnostics at this interval. Use <=0 to disable.",  # 帮助信息
    )
    return parser.parse_args()  # 返回解析后的参数


if __name__ == "__main__":  # 若作为主程序运行
    args = _parse_args()  # 解析命令行参数
    main(  # 调用主函数
        task=args.task,  # 传入任务名
        manipulator=args.manipulator,  # 传入机械臂型号
        end_effector=args.end_effector,  # 传入末端执行器型号
        dataset_root=args.dataset_root,  # 传入数据集根目录
        tracker_endpoint=args.tracker_endpoint,  # 传入追踪器端点
        tracker_topic=args.tracker_topic,  # 传入追踪器主题
        tracker_id=args.tracker_id,  # 传入追踪器 ID
        tracker_side=args.tracker_side,  # 传入追踪器角色
        tracker_discovery_timeout_sec=args.tracker_discovery_timeout_sec,  # 传入发现超时
        manus_url=args.manus_url,  # 传入 Manus 地址
        debug_every_sec=args.debug_every_sec,  # 传入调试间隔
    )
