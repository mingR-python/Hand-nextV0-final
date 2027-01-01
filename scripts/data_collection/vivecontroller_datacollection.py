"""Collect LeRobot episodes with a Vive Controller.

This script runs a DexSuite environment, reads pose and gripper commands from a
Vive Controller, and logs successful episodes using LeRobotLogger.

Controls:
  - Trackpad press: reset the environment and drop the current buffer.

Episode policy:
  - Save episodes only when the environment reports success.
  - Drop episodes on termination or truncation.
"""  # 模块文档字符串：用 Vive 控制器采集 LeRobot 片段；触摸板按下复位，仅保存成功片段

import argparse  # 导入命令行参数解析模块
import contextlib  # 导入上下文管理工具：忽略清理时异常
from datetime import datetime  # 导入 datetime：生成时间戳目录名
from pathlib import Path  # 导入 Path：路径操作

import torch  # 导入 PyTorch：张量创建

import dexsuite as ds  # 导入 DexSuite 库并简写为 ds：创建仿真环境
from dexsuite.devices.vive_controller import (  # 从 Vive 控制器模块导入以下内容
    DEFAULT_ZMQ_ENDPOINT,  # 默认 ZMQ 端点
    DEFAULT_ZMQ_TOPIC,  # 默认 ZMQ 主题
    ViveController,  # Vive 控制器类
)
from dexsuite.utils.lerobot_logger import LeRobotLogger  # 导入 LeRobot 记录器
try:  # 尝试以包内路径导入 AutoPauser
    from scripts.data_collection.autopauser import AutoPauser  # 从 scripts.data_collection 包导入
except ModuleNotFoundError as exc:  # 若模块找不到
    if exc.name != "scripts":  # 若缺失的不是 scripts 包本身（是其他依赖缺失）
        raise  # 则重新抛出异常
    from autopauser import AutoPauser  # 否则退化为直接导入（脚本单独运行场景）

CTRL_HZ = 20  # 仿真控制频率（Hz）
DEFAULT_TASK = "pick_place_fruit"  # 默认任务名
DEFAULT_MANIPULATOR = "ur5"  # 默认机械臂型号
DEFAULT_END_EFFECTOR = "robotiq"  # 默认末端执行器型号
DEFAULT_DATASET_ROOT = "collected_dataset"  # 默认数据集根目录
DEFAULT_CONTROLLER_ID = "controller_1"  # 默认控制器 ID
DEFAULT_CONTROLLER_SIDE = "left"  # 默认控制器侧别
DEFAULT_CONTROLLER_SOURCE = "auto"  # 默认位姿来源
DEFAULT_CONTROLLER_TRANSPORT = "zmq"  # 默认传输后端
DEFAULT_CONTROLLER_ENDPOINT = DEFAULT_ZMQ_ENDPOINT  # 默认控制器端点（沿用 ZMQ 默认端点）
DEFAULT_CONTROLLER_TOPIC = DEFAULT_ZMQ_TOPIC  # 默认控制器主题（沿用 ZMQ 默认主题）
DEFAULT_CONTROLLER_DISCOVERY_TIMEOUT_SEC = 3.0  # 默认控制器发现超时（秒）
DEFAULT_CONTROLLER_RECV_TIMEOUT_MS = 100  # 默认单次接收超时（毫秒）
DEFAULT_CONTROLLER_STALE_TIMEOUT_SEC = 0.5  # 默认样本新鲜度超时（秒）
DEFAULT_CONTROLLER_HAPTICS = True  # 默认启用触觉反馈
DEFAULT_AUTO_PAUSE_THRESHOLD = 0.005  # 默认动作维度移动阈值（用于自动暂停记录）
DEFAULT_GRIP_HOLD_SEC = 0.5  # 默认夹爪闭合后继续执行的秒数
VIVE_CONTROLLER_ACTION_DIM = 8  # Vive 控制器动作维度数（位姿 7 + 夹爪 1）


def get_device() -> torch.device:  # 定义获取 torch 计算设备的函数
    """Return the torch device used for actions.

    Returns:
        The preferred torch device (CUDA if available, otherwise CPU).
    """  # 函数文档字符串：返回动作所用 torch 设备（优先 CUDA，否则 CPU）
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 若 CUDA 可用返回 cuda，否则返回 cpu


def _as_bool(val) -> bool:  # 定义把任意值转换为布尔值的辅助函数
    """Converts a potential tensor, array, or scalar value to a simple boolean.

    Args:
        val: The value to convert. Can be a torch.Tensor, np.ndarray,
             bool, or int.

    Returns:
        bool: The Python boolean representation of the value.
    """  # 函数文档字符串：把张量、数组或标量转换为布尔值
    if hasattr(val, "item"):  # 若带 .item() 方法
        return bool(val.item())  # 取出标量再转布尔
    return bool(val)  # 否则直接转布尔


def _safe_path_part(value: str) -> str:  # 定义清洗路径片段值的辅助函数
    """Sanitize a value so it can be used as one component of a path.

    Args:
        value: Raw value to include in a generated dataset path.

    Returns:
        A non-empty string containing only alphanumeric characters, dashes, and
        underscores.
    """  # 函数文档字符串：清洗数值使其可作为路径组成部分
    text = str(value).strip()  # 转字符串并去首尾空白
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text)  # 仅保留字母数字与 -_，其余替换为下划线
    return safe.strip("_") or "unnamed"  # 去除首尾下划线，为空则返回 "unnamed"


def _collection_dataset_dir(  # 定义构建采集输出目录路径的函数
    dataset_root: str | Path,  # 数据集根目录
    task: str,  # 任务名
    manipulator: str,  # 机械臂名
    end_effector: str,  # 末端执行器名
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
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")  # 生成时间戳字符串
    task_name = _safe_path_part(task)  # 清洗任务名
    manip_name = _safe_path_part(manipulator)  # 清洗机械臂名
    ee_name = _safe_path_part(end_effector)  # 清洗末端执行器名
    dataset_name = f"{task_name}_{manip_name}_{ee_name}_{timestamp}"  # 拼接目录名
    return Path(dataset_root) / task_name / dataset_name  # 返回完整路径


def main(  # 定义主函数（参数仅能按关键字传入）
    *,  # 后续参数仅能按关键字传入
    task: str = DEFAULT_TASK,  # 任务名
    manipulator: str = DEFAULT_MANIPULATOR,  # 机械臂型号
    end_effector: str = DEFAULT_END_EFFECTOR,  # 末端执行器型号
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,  # 数据集根目录
    controller_id: str = DEFAULT_CONTROLLER_ID,  # 控制器 ID
    controller_side: str = DEFAULT_CONTROLLER_SIDE,  # 控制器侧别
    controller_source: str = DEFAULT_CONTROLLER_SOURCE,  # 位姿来源
    controller_transport: str = DEFAULT_CONTROLLER_TRANSPORT,  # 传输后端
    controller_endpoint: str = DEFAULT_CONTROLLER_ENDPOINT,  # 控制器端点
    controller_topic: str = DEFAULT_CONTROLLER_TOPIC,  # 控制器主题
    controller_discovery_timeout_sec: float = DEFAULT_CONTROLLER_DISCOVERY_TIMEOUT_SEC,  # 发现超时（秒）
    controller_recv_timeout_ms: int = DEFAULT_CONTROLLER_RECV_TIMEOUT_MS,  # 接收超时（毫秒）
    controller_stale_timeout_sec: float = DEFAULT_CONTROLLER_STALE_TIMEOUT_SEC,  # 样本新鲜度超时（秒）
    haptics: bool = DEFAULT_CONTROLLER_HAPTICS,  # 是否启用触觉反馈
    auto_pause_threshold: float = DEFAULT_AUTO_PAUSE_THRESHOLD,  # 自动暂停阈值
    grip_hold_sec: float = DEFAULT_GRIP_HOLD_SEC,  # 夹爪闭合后继续执行秒数
):
    """Run Vive Controller data collection.

    Args:
        task: DexSuite task name to instantiate.
        manipulator: Manipulator model used by the single-arm robot.
        end_effector: End-effector or gripper model used by the robot.
        dataset_root: Root directory for saved LeRobot datasets.
        controller_id: Vive controller name or serial to select.
        controller_side: Controller role label to select, such as left or right.
        controller_source: Pose representation source used by the controller.
        controller_transport: Backend transport, such as zmq, openvr, or survive.
        controller_endpoint: ZMQ endpoint used when the transport is zmq.
        controller_topic: ZMQ topic used when the transport is zmq.
        controller_discovery_timeout_sec: Seconds to wait for initial samples.
        controller_recv_timeout_ms: Per-receive ZMQ timeout in milliseconds.
        controller_stale_timeout_sec: Maximum age for fresh controller samples.
        haptics: Whether controller haptic feedback is enabled.
        auto_pause_threshold: Per-action-dimension movement threshold for logging.
        grip_hold_sec: Seconds to continue stepping after a gripper close toggle.
    """  # 函数文档字符串：运行 Vive 控制器数据采集
    env = ds.make(  # 创建 DexSuite 仿真环境
        task,  # 任务名
        sim=ds.options.SimOptions(control_hz=CTRL_HZ),  # 仿真控制频率
        robot=ds.options.RobotOptions(  # 机器人配置
            single=ds.options.ArmOptions(  # 单臂配置
                manipulator=manipulator,  # 机械臂型号
                gripper=end_effector,  # 手爪型号
                manipulator_controller=ds.options.ControllerOptions(  # 机械臂控制器
                    name="osc_pose_abs_quat",  # 控制器名：绝对四元数位姿 OSC
                    config={"normalized": False},  # 不使用归一化
                ),
            ),
        ),
        render_mode="human",  # 人类可视渲染
    )
    dataset_dir = _collection_dataset_dir(  # 构建数据集输出目录
        dataset_root,  # 根目录
        task,  # 任务名
        manipulator,  # 机械臂名
        end_effector,  # 末端执行器名
    )
    print(f"Saving collected dataset to {dataset_dir}", flush=True)  # 打印数据集保存路径并刷新
    logger = LeRobotLogger(task=task, env=env, dataset_dir=dataset_dir)  # 创建 LeRobot 记录器
    autopauser = AutoPauser(  # 创建自动暂停器
        VIVE_CONTROLLER_ACTION_DIM,  # 动作维度
        [auto_pause_threshold] * VIVE_CONTROLLER_ACTION_DIM,  # 每个维度的移动阈值
    )
    obs, info = env.reset()  # 重置环境获取初始观测
    dev = get_device()  # 获取计算设备

    print(  # 打印控制器连接信息
        "Connecting Vive Controller with "
        f"transport={controller_transport!r} endpoint={controller_endpoint!r} "
        f"topic={controller_topic!r} controller_id={controller_id!r} "
        f"side={controller_side!r}.",
        flush=True,
    )
    vc = ViveController(  # 创建 Vive 控制器客户端
        controller_id=controller_id,  # 控制器 ID
        side=controller_side,  # 侧别
        source=controller_source,  # 位姿来源
        transport=controller_transport,  # 传输后端
        endpoint=controller_endpoint,  # 端点
        topic=controller_topic,  # 主题
        discovery_timeout_sec=controller_discovery_timeout_sec,  # 发现超时
        recv_timeout_ms=controller_recv_timeout_ms,  # 接收超时
        stale_timeout_sec=controller_stale_timeout_sec,  # 新鲜度超时
        haptics=haptics,  # 触觉反馈
    )
    grip = False  # 初始化夹爪状态为 False（张开）
    grip_countdown = 0  # 初始化夹爪倒计时
    count = 0  # 成功片段计数器
    try:  # 外层 try 保证清理
        try:  # 内层 try 捕获键盘中断
            while True:  # 主循环
                action = vc.get_action()  # 读取控制器动作
                x, y, z, qw, qx, qy, qz = action.get("pose")  # 解包位姿（位置+四元数）
                gripper = float(action.get("gripper")[0])  # 读取夹爪指令值
                if gripper == 1:  # 若夹爪指令为闭合
                    grip = not grip  # 翻转夹爪状态
                    grip_countdown = int(grip_hold_sec * CTRL_HZ)  # 设置夹爪保持步数
                g = -1 if grip else 1  # 根据夹爪状态取夹爪动作值（-1 闭合，1 张开）
                action_list = [x, y, z, qw, qx, qy, qz, g]  # 组装完整动作列表

                if action.get("buttons").get("trackpad_pressed"):  # 若触摸板被按下
                    logger.clear_buffer()  # 清空记录器缓存
                    print("[RESET] Environment Reset")  # 打印复位提示
                    obs, info = env.reset()  # 重置环境
                    grip = True  # 复位后夹爪置为闭合
                    continue  # 跳过本次循环
                if not autopauser.check_movement(action_list):  # 若动作未超过移动阈值（自动暂停）
                    if grip_countdown > 0:  # 若夹爪倒计时未结束
                        grip_countdown -= 1  # 倒计时减 1
                    else:  # 否则
                        continue  # 跳过本次循环（不记录、不仿真）

                action_tensor = torch.tensor(  # 转为 PyTorch 张量
                    action_list,  # 动作数据
                    dtype=torch.float32,  # 类型 float32
                    device=dev,  # 设备
                )
                with torch.no_grad():  # 关闭梯度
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

                is_done = bool(terminated) or bool(truncated)  # 判断是否结束

                if success:  # 若成功
                    print(logger.ds.episode_buffer["size"])  # 打印片段缓冲大小
                    count += 1  # 成功计数加 1
                    print(f"SUCCESS {count} - saving episode")  # 打印保存提示

                    logger.save_episode()  # 保存片段
                    print(f"SUCCESS {count}— episode saved")  # 打印已保存提示
                    grip = True  # 复位后夹爪置为闭合
                    wait_for_reset(vc, logger)  # 等待用户确认
                    obs = next_obs  # 更新观测

                elif is_done:  # 否则若结束
                    print("END (failure/terminated/truncated) - dropping attempt")  # 打印丢弃提示
                    logger.clear_buffer()  # 清空缓存
                    grip = True  # 复位后夹爪置为闭合
                    wait_for_reset(vc, logger)  # 等待用户确认
                    obs = next_obs  # 更新观测

                else:  # 否则
                    obs = next_obs  # 更新观测
        except KeyboardInterrupt:  # 捕获键盘中断
            print("\nInterrupted by user. Not saving partial attempts (by design).")  # 打印中断提示

        logger.close()  # 关闭记录器
        print("Dataset finalized.")  # 打印数据集定稿

    finally:  # 清理块
        with contextlib.suppress(Exception):  # 忽略可能异常
            vc.close()  # 关闭控制器
        env.close()  # 关闭环境
        print("Environment and ViveController closed.")  # 打印关闭提示


def wait_for_reset(vc, logger):  # 定义等待用户确认下一回合的函数
    """Block until the user confirms the next episode can start.

    Args:
        vc: Vive Controller instance.
        logger: LeRobotLogger used to clear any buffered steps.
    """  # 函数文档字符串：阻塞直到用户确认可开始下一回合
    print("Please go back to origin position and recalibrate")  # 提示回到原点并重标定
    while True:  # 无限循环等待
        action = vc.get_action()  # 读取控制器动作
        if action.get("buttons").get("grip_button", False) or action.get("buttons").get(  # 若握把按钮被按下
            "grip",  # 备用握把键名
            False,  # 默认 False
        ):
            logger.clear_buffer()  # 清空记录器缓冲
            return  # 结束等待


def _parse_args() -> argparse.Namespace:  # 定义解析命令行参数的函数
    """Parse command-line arguments for Vive Controller data collection.

    Returns:
        Parsed command-line arguments.
    """  # 函数文档字符串：解析 Vive 控制器数据采集的命令行参数
    parser = argparse.ArgumentParser(  # 创建参数解析器
        description="Collect single-arm episodes with a Vive Controller.",  # 程序描述
    )
    parser.add_argument(  # 添加 --task 参数
        "--task",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_TASK,  # 默认任务名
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
    parser.add_argument(  # 添加 --controller-id 参数
        "--controller-id",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_CONTROLLER_ID,  # 默认控制器 ID
        help="Remote Vive controller name or serial.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --controller-side 参数
        "--controller-side",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_CONTROLLER_SIDE,  # 默认侧别
        help="Controller role label to select, such as left, right, or any.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --controller-source 参数
        "--controller-source",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_CONTROLLER_SOURCE,  # 默认来源
        help="Controller pose source: auto, quat, euler/rpy, or matrix.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --controller-transport 参数
        "--controller-transport",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_CONTROLLER_TRANSPORT,  # 默认传输后端
        help="Controller backend transport: zmq, openvr, or survive.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --controller-endpoint 参数
        "--controller-endpoint",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_CONTROLLER_ENDPOINT,  # 默认端点
        help="Vive controller ZMQ endpoint to connect to.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --controller-topic 参数
        "--controller-topic",  # 参数名
        type=str,  # 字符串类型
        default=DEFAULT_CONTROLLER_TOPIC,  # 默认主题
        help="Vive controller ZMQ topic to subscribe to.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --controller-discovery-timeout-sec 参数
        "--controller-discovery-timeout-sec",  # 参数名
        type=float,  # 浮点类型
        default=DEFAULT_CONTROLLER_DISCOVERY_TIMEOUT_SEC,  # 默认发现超时
        help="Seconds to wait for initial Vive controller samples.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --controller-recv-timeout-ms 参数
        "--controller-recv-timeout-ms",  # 参数名
        type=int,  # 整数类型
        default=DEFAULT_CONTROLLER_RECV_TIMEOUT_MS,  # 默认接收超时
        help="Per-receive ZMQ timeout in milliseconds.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --controller-stale-timeout-sec 参数
        "--controller-stale-timeout-sec",  # 参数名
        type=float,  # 浮点类型
        default=DEFAULT_CONTROLLER_STALE_TIMEOUT_SEC,  # 默认新鲜度超时
        help="Seconds before the latest Vive controller sample is stale.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --haptics 参数（布尔开关）
        "--haptics",  # 参数名
        action=argparse.BooleanOptionalAction,  # 支持 --haptics / --no-haptics 形式
        default=DEFAULT_CONTROLLER_HAPTICS,  # 默认启用
        help="Enable controller haptic feedback.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --auto-pause-threshold 参数
        "--auto-pause-threshold",  # 参数名
        type=float,  # 浮点类型
        default=DEFAULT_AUTO_PAUSE_THRESHOLD,  # 默认阈值
        help="Per-action-dimension movement threshold before logging a new step.",  # 帮助信息
    )
    parser.add_argument(  # 添加 --grip-hold-sec 参数
        "--grip-hold-sec",  # 参数名
        type=float,  # 浮点类型
        default=DEFAULT_GRIP_HOLD_SEC,  # 默认保持秒数
        help="Seconds to continue stepping after a gripper close toggle.",  # 帮助信息
    )
    return parser.parse_args()  # 返回解析后的参数


if __name__ == "__main__":  # 若作为主程序运行
    args = _parse_args()  # 解析命令行参数
    main(  # 调用主函数
        task=args.task,  # 传入任务名
        manipulator=args.manipulator,  # 传入机械臂型号
        end_effector=args.end_effector,  # 传入末端执行器型号
        dataset_root=args.dataset_root,  # 传入数据集根目录
        controller_id=args.controller_id,  # 传入控制器 ID
        controller_side=args.controller_side,  # 传入控制器侧别
        controller_source=args.controller_source,  # 传入位姿来源
        controller_transport=args.controller_transport,  # 传入传输后端
        controller_endpoint=args.controller_endpoint,  # 传入端点
        controller_topic=args.controller_topic,  # 传入主题
        controller_discovery_timeout_sec=args.controller_discovery_timeout_sec,  # 传入发现超时
        controller_recv_timeout_ms=args.controller_recv_timeout_ms,  # 传入接收超时
        controller_stale_timeout_sec=args.controller_stale_timeout_sec,  # 传入新鲜度超时
        haptics=args.haptics,  # 传入触觉反馈
        auto_pause_threshold=args.auto_pause_threshold,  # 传入自动暂停阈值
        grip_hold_sec=args.grip_hold_sec,  # 传入夹爪保持秒数
    )
