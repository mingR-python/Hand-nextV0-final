"""Demonstrates controlling a single-arm LeRobot environment using a Spacemouse.

This script initializes a 'reach' task, captures user input from a Spacemouse
device, and passes the actions to the environment. It uses LeRobotLogger
to record and save only successful episodes.

Key Controls:
- Spacemouse: Controls the end-effector pose and gripper.
- Spacemouse Buttons (Reset): Pressing the reset button will drop the
  current trajectory and reset the environment without saving.

Episode Logic:
- Only episodes marked with 'success' are saved.
- Failed, terminated, or truncated episodes are dropped.
- A KeyboardInterrupt (Ctrl+C) will stop the script and finalize the
  dataset, discarding any in-progress (partial) episode.
"""  # 模块文档字符串：演示用 Spacemouse 控制单臂 LeRobot 环境，仅记录并保存成功片段

import torch  # 导入 PyTorch：用于张量创建

import dexsuite as ds  # 导入 DexSuite 库并简写为 ds：用于创建仿真环境
from dexsuite.devices import Spacemouse  # 导入 Spacemouse 设备：读取鼠标控制输入
from dexsuite.utils import get_device  # 导入 get_device：获取计算设备
from dexsuite.utils.lerobot_logger import LeRobotLogger  # 导入 LeRobot 记录器：保存采集数据


def main():  # 定义主函数：运行 Spacemouse 演示
    """Main function to run the Spacemouse demonstration."""  # 函数文档字符串：运行 Spacemouse 演示的主函数
    task = "lift"  # 任务名称：lift
    env = ds.make(  # 创建 DexSuite 仿真环境
        task,  # 任务名
        manipulator="franka",  # 机械臂型号 franka
        gripper="allegro",  # 手爪型号 allegro
        arm_control="osc_pose",  # 机械臂控制方式：OSC 位姿控制
        gripper_control="joint_position",  # 手爪控制方式：关节位置控制
        render_mode="human",  # 人类可视渲染
        control_hz=20,  # 控制频率 20 Hz
        cameras=["front", "wrist", "right_side"],  # 相机：前视、腕部、右侧
        n_envs=1,  # 环境数量 1
    )
    logger = LeRobotLogger(task=task, env=env)  # 创建 LeRobot 记录器
    obs, info = env.reset()  # 重置环境获取初始观测
    dev = get_device()  # 获取计算设备
    gripper_dim = int(env.robot.hand_ctrl.action_space().shape[0])  # 读取手爪动作空间维度

    sm = Spacemouse(  # 创建 Spacemouse 设备
        path_or_ids=None,  # 不指定路径或 ID（自动发现）
        controller="OSCPose",  # 控制器类型：OSC 位姿
        normalized=True,  # 使用归一化输出
        deadzone=50,  # 死区阈值
    )

    try:  # 外层 try 保证清理
        try:  # 内层 try 捕获键盘中断
            while True:  # 主循环

                action = sm.get_action()  # 读取 Spacemouse 动作
                action_list = action.get("pose") + action.get("gripper") * gripper_dim  # 拼接位姿与手爪动作（手爪动作按维度扩展）
                action_tensor = torch.tensor(  # 转为 PyTorch 张量
                    action_list,  # 动作数据
                    dtype=torch.float32,  # 类型 float32
                    device=dev,  # 设备
                )

                if action.get("reset") == [1] or action.get("reset") is True:  # 若按下复位按钮
                    logger.clear_buffer()  # 清空记录器缓存
                    obs, info = env.reset()  # 重置环境
                    continue  # 跳过本次循环

                # 2) take the step  # 第二步：执行一步仿真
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
                is_done = bool(terminated) or bool(truncated)  # 判断是否结束

                if success:  # 若成功
                    print("SUCCESS - saving episode")  # 打印保存提示
                    logger.save_episode()  # 保存片段
                    obs = next_obs  # 更新观测
                elif is_done:  # 否则若结束
                    print("END (failure/terminated/truncated) - dropping attempt")  # 打印丢弃提示
                    logger.clear_buffer()  # 清空缓存
                    obs = next_obs  # 更新观测
                else:  # 否则
                    # continue rollout  # 继续轨迹推演
                    obs = next_obs  # 更新观测
        except KeyboardInterrupt:  # 捕获键盘中断
            print("\nInterrupted by user. Not saving partial attempts (by design).")  # 打印中断提示

        logger.close()  # 关闭记录器
        print("Dataset finalized.")  # 打印数据集定稿

    finally:  # 清理块
        env.close()  # 关闭环境
        sm.close()  # 关闭 Spacemouse
        print("Environment and Spacemouse closed.")  # 打印关闭提示


if __name__ == "__main__":  # 若作为主程序运行
    main()  # 调用主函数
