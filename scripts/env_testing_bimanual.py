"""Manual bimanual environment smoke test with Vive/Manus inputs."""
# 使用 Vive/Manus 输入对双臂环境做手动冒烟测试（中文释义）。

import argparse  # 命令行参数解析

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算

import dexsuite as ds  # DexSuite 仿真框架
from dexsuite.devices import ViveTracker  # Vive 追踪器
from dexsuite.devices.external_reset_helper import ExternalResetHelper  # 外部重置辅助器
from dexsuite.devices.manus_geort import ManusGeort  # Manus 数据手套接口

ROBOTS = {  # 机器人组合字典
    "grip": ["franka", "robotiq"],  # 抓取组合：Franka 臂 + Robotiq 夹爪
    "integrated": ["trossen_vx300s"],  # 一体机：Trossen VX300s
    "hand": ["ur5", "allegro"],  # 灵巧手组合：UR5 臂 + Allegro 手
}


def get_device() -> torch.device:
    """Determines and returns the appropriate torch device (CUDA if available, else CPU).

    Returns:
        torch.device: The selected torch device.
    """
    # 确定并返回合适的 torch 设备（有 CUDA 用 CUDA，否则用 CPU）。
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 有 CUDA 返回 cuda，否则返回 cpu


def main(task, manip, gripper, d, e):  # noqa: C901
    """Run an interactive bimanual environment smoke test."""
    # 运行交互式双臂环境冒烟测试。
    n_envs = 3 if e else 1  # 若启用标志 e 则并行 3 个环境，否则 1 个
    try:  # 尝试加载 Vive 控制器
        vt = ViveTracker()  # 创建 Vive 追踪器
    except Exception:  # 加载失败则捕获异常
        print("Vive Controller could not be loaded")  # 打印加载失败提示
        vt = None  # 追踪器置空

    env = ds.make(  # 创建仿真环境
        task,  # 任务名
        sim=ds.options.SimOptions(control_hz=20, n_envs=n_envs),  # 仿真选项：控制频率 20Hz、环境数量
        robot=ds.options.RobotOptions(  # 机器人选项
            visualize_aabb=True,  # 可视化包围盒
            type_of_robot="bimanual",  # 机器人类型：双臂
            left=ds.options.ArmOptions(  # 左臂配置
                manipulator=manip,  # 机械臂型号
                manipulator_controller=ds.options.ControllerOptions(  # 机械臂控制器选项
                    name="osc_pose_abs_quat",  # 控制器名：绝对位姿四元数的操作空间控制
                    config={"normalized": False},  # 控制器配置：不使用归一化
                ),
                gripper_controller=ds.options.ControllerOptions(  # 夹爪控制器选项
                    name="joint_position",  # 控制器名：关节位置
                    config={"normalized": False},  # 控制器配置：不使用归一化
                ),
                gripper=gripper,  # 左夹爪型号
            ),  # 左臂配置结束
            right=ds.options.ArmOptions(  # 右臂配置
                manipulator=manip,  # 机械臂型号
                manipulator_controller=ds.options.ControllerOptions(  # 机械臂控制器选项
                    name="osc_pose_abs_quat",  # 控制器名：绝对位姿四元数的操作空间控制
                    config={"normalized": False},  # 控制器配置：不使用归一化
                ),
                gripper_controller=ds.options.ControllerOptions(  # 夹爪控制器选项
                    name="joint_position",  # 控制器名：关节位置
                    config={"normalized": False},  # 控制器配置：不使用归一化
                ),
                gripper=gripper,  # 右夹爪型号
            ),  # 右臂配置结束
        ),  # 机器人选项结束
        render_mode="human",  # 渲染模式：人工查看窗口
    )

    gripper_dim = int(env.robot.left.hand_ctrl.action_space().shape[0])  # 取左臂夹爪动作空间维度

    manus = ManusGeort(url="ws://127.0.0.1:8767", expected_dim=gripper_dim)  # 连接本机 Manus 手套并指定期望维度
    trigger_keys = {"r": None, "d": env.reset}  # 触发键映射：r 无操作、d 重置环境
    if vt is not None:  # 若 Vive 追踪器可用
        trigger_keys = {"r": vt.recalibrate, "d": env.reset}  # r 键改为重新校准追踪器
    ext_reset = ExternalResetHelper(trigger_keys)  # 用触发键创建外部重置辅助器
    dev = get_device()  # 获取计算设备
    env.reset()  # 重置环境
    print(env.robot._layout)  # 打印机器人布局
    print("Task:", task)  # 打印任务名
    print("Manipulator:", manip)  # 打印机械臂型号
    print("Gripper:", gripper)  # 打印夹爪型号

    counter = 0  # 步数计数器
    action = {"pose": [0, 0, 0, 1, 0, 0, 0], "gripper": [0]}  # 初始动作：零平移、单位四元数、夹爪全关
    try:  # 主循环外层异常处理
        try:  # 内层捕获键盘中断
            while True:  # 无限循环实时控制
                counter += 1  # 步数加一
                if vt is not None:  # 若追踪器可用
                    action = vt.get_action()  # 读取追踪器动作
                x, y, z, qw, qx, qy, qz = action.get("pose")  # 解包位姿（平移 + 四元数）
                grip = manus.get_action()  # 读取手套夹爪动作
                action_list = np.concatenate(  # 拼接位姿与夹爪动作
                    [np.array([x, y, z, qw, qx, qy, qz]), grip],  # 位姿数组与夹爪数组
                )
                action_list = np.concatenate([action_list, action_list])  # 复制一份供左右双臂
                if e:  # 若为并行环境模式
                    action_list = [action_list, action_list, action_list]  # 复制 3 份动作

                action_tensor = torch.tensor(  # 转为张量
                    action_list,  # 动作列表
                    dtype=torch.float32,  # 浮点类型
                    device=dev,  # 设备
                )
                with torch.no_grad():  # 关闭梯度计算
                    _next_obs, _reward, terminated, truncated, info = env.step(  # 执行一步环境
                        action_tensor,  # 动作张量
                    )

                success = info.get("success", [False for _ in range(n_envs)]).to(  # 读取成功标志并转布尔
                    torch.bool,  # 布尔类型
                )

                is_done = torch.logical_or(  # 逻辑或得到结束标志
                    terminated.to(torch.bool),  # 终止标志转布尔
                    truncated.to(torch.bool),  # 截断标志转布尔
                )
                if ext_reset.key_pressed() == "d":  # 若按下 d 键
                    d = True  # 设置 d 标志为真
                if e:  # 若为并行环境模式
                    is_done = [i + 1 <= counter % 4 for i in range(3)]  # 按步数轮流生成 3 个环境的结束标志
                    for i in range(n_envs):  # 遍历每个环境
                        if success[i]:  # 若该环境成功
                            print(f"SUCCESS for env {i}")  # 打印成功
                            env.reset_env_idx([i])  # 重置该环境
                        elif is_done[i]:  # 若该环境结束
                            print(f"END (failure/terminated/truncated)  for env {i}")  # 打印结束提示

                            env.reset_env_idx([i])  # 重置该环境
                elif success:  # 单环境下若成功
                    print("SUCCESS ")  # 打印成功
                    env.reset()  # 重置环境
                elif is_done:  # 单环境下若结束
                    print("END (failure/terminated/truncated) ")  # 打印结束提示

                    env.reset()  # 重置环境

                if d:  # 若 d 标志为真
                    print("RESETING DUE TO SETTING d")  # 打印重置提示
                    env.reset()  # 重置环境
        except KeyboardInterrupt:  # 捕获键盘中断
            print("\nInterrupted by user.")  # 打印用户中断提示

    finally:  # 无论异常与否
        env.close()  # 关闭环境
        print("Environment closed.")  # 打印环境已关闭


if __name__ == "__main__":  # 作为主程序执行
    parser = argparse.ArgumentParser(description="script for testing environments")  # 参数解析器
    parser.add_argument("arg1", help="<a,b,c>: the type of robot")  # 位置参数：机器人类型
    parser.add_argument("arg2", help="<d,e>: reset or other options")  # 位置参数：重置或其它选项
    parser.add_argument(  # 可选参数：任务名
        "--task",  # 参数名
        type=str,  # 字符串类型
        default="lift",  # 默认任务 lift
        help="Specify the task name.",  # 帮助说明
    )

    args = parser.parse_args()  # 解析参数

    task = args.task  # 读取任务名

    manip = ROBOTS[args.arg1][0]  # 读取机械臂型号

    gripper = ROBOTS[args.arg1][1] if len(ROBOTS[args.arg1]) > 1 else None  # 有第二项则读夹爪，否则为空

    flag_d = args.arg2 == "d"  # 解析 d 标志
    flag_e = args.arg2 == "e"  # 解析 e 标志
    main(task, manip, gripper, flag_d, flag_e)  # 调用主函数
