"""Collect LeRobot episodes with Vive Tracker arm control and Manus hand input.

This script runs a DexSuite environment, uses a Vive Tracker to command the arm
pose, and reads a Manus glove joint stream (via WebSocket) to command the hand
gripper joints. Successful episodes are recorded with LeRobotLogger.
"""  # 模块文档字符串：用 Vive 追踪器控制机械臂、用 Manus 手套输入控制手部，采集 LeRobot 数据片段；成功片段用 LeRobotLogger 记录

import numpy as np  # 导入 NumPy：用于数组拼接与数值计算
import torch  # 导入 PyTorch：用于张量创建与设备管理

import dexsuite as ds  # 导入 DexSuite 库并简写为 ds：用于创建仿真环境
from dexsuite.devices.external_reset_helper import ExternalResetHelper  # 导入外部复位助手：处理键盘触发的复位事件
from dexsuite.devices.manus_geort import ManusGeort  # 导入 Manus 手套数据流客户端：读取手指关节角度
from dexsuite.devices.vive_tracker import ViveTracker  # 导入 Vive 追踪器客户端：读取机械臂位姿控制输入
from dexsuite.utils.lerobot_logger import LeRobotLogger  # 导入 LeRobot 数据集记录器：保存采集到的数据片段

CTRL_HZ = 20  # 仿真控制频率（Hz）：每秒 20 步


def get_device() -> torch.device:  # 定义获取 torch 计算设备的函数
    """Return the torch device used for actions.

    Returns:
        The preferred torch device (CUDA if available, otherwise CPU).
    """  # 函数文档字符串：返回动作所用的 torch 设备（优先 CUDA，否则 CPU）
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 若 CUDA 可用则返回 cuda 设备，否则返回 cpu 设备


def _as_bool(val) -> bool:  # 定义将任意值转换为布尔值的辅助函数
    """Converts a potential tensor, array, or scalar value to a simple boolean.

    Args:
        val: The value to convert. Can be a torch.Tensor, np.ndarray,
             bool, or int.

    Returns:
        bool: The Python boolean representation of the value.
    """  # 函数文档字符串：把张量、数组或标量值转换为简单布尔值
    if hasattr(val, "item"):  # 若该值带 .item() 方法（张量/数组标量）
        return bool(val.item())  # 则取出其标量值再转布尔
    return bool(val)  # 否则直接转布尔




def main():  # 定义主函数：运行基于 Manus 手套的双手数据采集
    """Run Manus-based hand data collection."""  # 函数文档字符串：运行基于 Manus 手套的手部数据采集
    task = "bimanual_stack_mid_air"  # 任务名称：双手中空堆叠任务
    manip = "ur5"  # 机械臂型号：UR5
    gripper = "allegro"  # 手部/夹爪型号：Allegro
    env = ds.make(  # 根据配置创建 DexSuite 仿真环境
        task,  # 传入任务名称
        sim=ds.options.SimOptions(control_hz=CTRL_HZ),  # 设置仿真控制频率
        robot=ds.options.RobotOptions(  # 配置机器人选项
            visualize_aabb=False,  # 关闭包围盒可视化
            type_of_robot="bimanual",  # 机器人类型为双手（双臂）
            left=ds.options.ArmOptions(  # 配置左臂选项
                manipulator=manip,  # 左臂机械臂型号
                manipulator_controller=ds.options.ControllerOptions(  # 配置左臂主控制器
                    name="osc_pose_abs_quat",  # 控制器名：绝对四元数位姿的 OSC 控制器
                    config={"normalized": False},  # 不使用归一化动作
                ),
                gripper_controller=ds.options.ControllerOptions(  # 配置左臂手部控制器
                    name="joint_position",  # 控制器名：关节位置控制
                    config={"normalized": False},  # 不使用归一化
                ),
                gripper=gripper+"_left",  # 左手爪名称：allegro_left
            ),
            right=ds.options.ArmOptions(  # 配置右臂选项
                manipulator=manip,  # 右臂机械臂型号
                manipulator_controller=ds.options.ControllerOptions(  # 配置右臂主控制器
                    name="osc_pose_abs_quat",  # 控制器名：绝对四元数位姿的 OSC 控制器
                    config={"normalized": False},  # 不使用归一化动作
                ),
                gripper_controller=ds.options.ControllerOptions(  # 配置右臂手部控制器
                    name="joint_position",  # 控制器名：关节位置控制
                    config={"normalized": False},  # 不使用归一化
                ),
                gripper=gripper+"_right",  # 右手爪名称：allegro_right
            ),
        ),
        cameras=["front", "wrist"],  # 使用的相机：前视与腕部相机
        render_mode="human",  # 渲染模式：人类可视窗口
    )
    gripper_dim = int(env.robot.left.hand_ctrl.action_space().shape[0])  # 读取左手爪动作空间维度（即手部关节数）

    # Tracker input  # 追踪器输入部分
    vt_right = ViveTracker(tracker_id="tracker_1", side="right")  # 创建右手 Vive 追踪器（ID 为 tracker_1）
    manus_right = ManusGeort(url="ws://127.0.0.1:8767", expected_dim=gripper_dim)  # 创建右手 Manus 手套客户端，连接本地 WebSocket

    vt_left = ViveTracker(tracker_id="tracker_2", side="left")  # 创建左手 Vive 追踪器（ID 为 tracker_2）
    manus_left = ManusGeort(url="ws://127.0.0.1:8768", expected_dim=gripper_dim)  # 创建左手 Manus 手套客户端
    logger = LeRobotLogger(task=task, env=env)  # 创建 LeRobot 记录器

    trigger_keys = {"r": vt_right.recalibrate, "l": vt_left.recalibrate, "d": None}  # 定义按键触发映射：r/l 分别重标定左右追踪器，d 为丢弃复位
    ext_reset = ExternalResetHelper(trigger_keys)  # 创建外部复位助手并绑定按键


    obs, info = env.reset()  # 重置环境并获取初始观测与信息
    dev = get_device()  # 获取计算设备
    count = 0  # 初始化成功片段计数器
    try:  # 外层 try：保证最终清理资源
        try:  # 内层 try：捕获键盘中断
            while True:  # 主循环：持续采集
                if ext_reset.key_pressed() == "d":  # 若按下 d 键（丢弃当前轨迹）
                    logger.clear_buffer()  # 清空记录器缓存
                    obs, info = env.reset()  # 重置环境
                    continue  # 跳过本次循环继续下一轮

                action_left = vt_left.get_action()  # 读取左手追踪器的动作
                action_right = vt_right.get_action()  # 读取右手追踪器的动作
                grip_left = manus_left.get_action()  # 读取左手手套关节动作


                grip_right = manus_right.get_action()  # 读取右手手套关节动作

                action_left = np.concatenate([action_left.get("pose"), grip_left])  # 拼接左手位姿与手部关节动作
                action_right = np.concatenate([action_right.get("pose"), grip_right])  # 拼接右手位姿与手部关节动作
                action_list = np.concatenate([action_left, action_right])  # 拼接左右手动作得到完整动作向量
                action_tensor = torch.tensor(  # 将动作向量转为 PyTorch 张量
                    action_list,  # 动作数据
                    dtype=torch.float32,  # 数据类型 float32
                    device=dev,  # 放在目标设备上
                )

                with torch.no_grad():  # 关闭梯度计算以提升推理性能
                    next_obs, reward, terminated, truncated, info = env.step(  # 执行一步环境仿真
                        action_tensor,  # 输入动作张量
                    )

                logger.add_step_pre(  # 在仿真后记录该步数据
                    obs_before=obs,  # 步骤前的观测
                    action=action_tensor,  # 动作
                    reward=reward,  # 奖励
                    terminated=terminated,  # 是否终止
                    truncated=truncated,  # 是否截断
                    info=info,  # 额外信息
                )

                success = bool(info.get("success", False))  # 从信息中读取是否成功标志

                is_done = bool(terminated) or bool(truncated)  # 判断该回合是否结束（终止或截断）

                if success:  # 若成功
                    print(logger.ds.episode_buffer["size"])  # 打印当前片段缓冲大小
                    count += 1  # 成功计数加 1
                    print(f"SUCCESS — saving episode {count}")  # 打印保存提示

                    logger.save_episode()  # 保存该成功片段

                    print(f"SUCCESS — saved episode {count}")  # 打印已保存提示
                    wait_for_reset(ext_reset, logger)  # 等待操作员重新标定
                    obs = next_obs  # 更新当前观测

                elif is_done:  # 否则若回合结束（失败/终止/截断）
                    print("END (failure/terminated/truncated) — dropping attempt")  # 打印丢弃提示
                    logger.clear_buffer()  # 清空记录器缓存
                    wait_for_reset(ext_reset, logger)  # 等待重新标定
                    obs = next_obs  # 更新当前观测

                else:  # 否则（继续执行中）
                    obs = next_obs  # 更新当前观测
        except KeyboardInterrupt:  # 捕获键盘中断（Ctrl+C）
            print("\nInterrupted by user. Not saving partial attempts (by design).")  # 打印中断提示（按设计不保存部分片段）

        logger.close()  # 关闭记录器
        print("Dataset finalized.")  # 打印数据集已定稿

    finally:  # 最终清理块
        ext_reset.close()  # 关闭外部复位助手
        env.close()  # 关闭仿真环境
        print("Environment and ViveController closed.")  # 打印环境已关闭


def wait_for_reset(reset_helper, logger):  # 定义等待重新标定的函数
    """Wait for right and left tracker recalibration before the next episode."""  # 函数文档字符串：等待左右追踪器重新标定后再开始下一片段
    reset_right = False  # 初始化右手重标定标志为 False
    reset_left = False  # 初始化左手重标定标志为 False
    print(  # 打印提示信息
        "Episode: Please go back to origin position and recalibrate "
        "(right first, then left).",  # 提示先右手后左手回到原点并重标定
    )
    while not reset_right:  # 循环直到右手完成重标定
        out = reset_helper.key_pressed()  # 读取当前按下的按键
        if out == "r":  # 若按下 r 键



            reset_right = True  # 标记右手重标定完成
    while not reset_left:  # 循环直到左手完成重标定
        out = reset_helper.key_pressed()  # 读取当前按下的按键
        if out == "l":  # 若按下 l 键

            reset_left = True  # 标记左手重标定完成
    logger.clear_buffer()  # 清空记录器缓存

if __name__ == "__main__":  # 若作为主程序运行
    main()  # 调用主函数
