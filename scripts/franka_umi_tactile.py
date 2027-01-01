"""Keyboard teleop for modular Franka with the UMI gripper (umi)."""
# 使用 UMI 夹爪（umi）对模块化 Franka 进行键盘遥操作（中文释义）。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析

import torch  # PyTorch 张量计算

import dexsuite as ds  # DexSuite 仿真框架


def _make_env(task: str, render_mode: str | None, control_hz: int):
    control_dt = 1.0 / float(control_hz)  # 由控制频率换算控制步长时间（秒）
    return ds.make(  # 创建并返回仿真环境
        task,  # 任务名
        sim=ds.options.SimOptions(control_hz=control_hz, n_envs=1),  # 仿真选项：控制频率、单环境
        robot=ds.options.RobotOptions(  # 机器人选项
            single=ds.options.ArmOptions(  # 单臂配置
                manipulator="franka",  # 机械臂型号：Franka
                gripper="umi",  # 夹爪型号：UMI
                manipulator_controller=ds.options.ControllerOptions(  # 机械臂控制器选项
                    name="osc_pose",  # 控制器名：操作空间位姿控制
                    config={  # 控制器配置字典
                        "normalized": False,  # 不使用归一化
                        "clip": False,  # 不裁剪输出
                        "lin_scale": 0.2,  # 平移缩放系数
                        "ang_scale": 2.5,  # 旋转缩放系数
                        "mink_dt": control_dt,  # Minkowski 求解时间步长
                        "mink_substeps": 8,  # Minkowski 子步数
                        "max_joint_step": 0.08,  # 单步最大关节变化量
                        "hard_stop_on_zero": True,  # 零目标时硬停止
                    },  # 控制器配置结束
                ),  # 机械臂控制器结束
                gripper_controller=ds.options.ControllerOptions(  # 夹爪控制器选项
                    name="joint_position",  # 控制器名：关节位置
                    config={"normalized": False},  # 控制器配置：不使用归一化
                ),  # 夹爪控制器结束
            ),  # 单臂配置结束
            visualize_tcp=False,  # 不显示工具中心点
            visualize_aabb=False,  # 不显示包围盒
        ),  # 机器人选项结束
        render_mode=render_mode,  # 渲染模式
    )


def _pad_summary(name: str, pad_obs: dict[str, torch.Tensor]) -> str:
    contact = int(float(pad_obs["contact"].reshape(-1)[0].item()) > 0.5)  # 接触标志：取首个元素是否大于 0.5
    force = pad_obs["force"].reshape(-1).detach().cpu()  # 力向量：展平并搬到 CPU
    force_norm = float(pad_obs["force_norm"].reshape(-1)[0].item())  # 力范数：取首个元素
    fx, fy, fz = (float(v) for v in force[:3])  # 解包力的前三个分量
    return (  # 返回格式化的触觉摘要字符串
        f"{name}: contact={contact} "  # 名称与接触标志
        f"force=({fx:+.4f}, {fy:+.4f}, {fz:+.4f}) "  # 三分量力
        f"|F|={force_norm:.4f}"  # 力范数
    )


class TactilePlotter:
    """Matplotlib viewer for the UMI tactile force grid."""
    # UMI 触觉力网格的 Matplotlib 查看器（中文释义）。

    def __init__(self) -> None:
        """Initialize the plot window and image handles."""
        # 初始化绘图窗口与图像句柄。
        import matplotlib.pyplot as plt  # 绘图库（按需导入）

        self._plt = plt  # 保存绘图模块引用
        self._plt.ion()  # 开启交互模式
        self._rows = 12  # 触觉网格行数
        self._cols = 32  # 触觉网格列数
        self._pad_names = ("left_elastomer", "right_elastomer")  # 左右弹性体名称
        self._fig, self._axes = plt.subplots(1, 2, figsize=(9, 4))  # 创建 1 行 2 列子图
        self._images = [  # 图像句柄列表
            self._axes[0].imshow(  # 左子图显示全零网格
                torch.zeros((12, 32)).cpu().numpy(),  # 12x32 零矩阵
                cmap="magma",  # magma 颜色映射
                vmin=0.0,  # 色标下限
                vmax=1.0,  # 色标上限
            ),
            self._axes[1].imshow(  # 右子图显示全零网格
                torch.zeros((12, 32)).cpu().numpy(),  # 12x32 零矩阵
                cmap="magma",  # magma 颜色映射
                vmin=0.0,  # 色标下限
                vmax=1.0,  # 色标上限
            ),
        ]
        self._axes[0].set_title("left_elastomer")  # 左子图标题
        self._axes[1].set_title("right_elastomer")  # 右子图标题
        for ax in self._axes:  # 遍历两个子图
            ax.set_xticks([])  # 清除横轴刻度
            ax.set_yticks([])  # 清除纵轴刻度
        self._fig.tight_layout()  # 紧凑布局
        self._fig.show()  # 显示窗口

    def _grid_images(self, tactile_obs: dict[str, dict[str, torch.Tensor]]) -> torch.Tensor:
        points = tactile_obs["tactile_points_raw"].detach().cpu()  # 取出原始触觉点并搬到 CPU
        if points.ndim == 3:  # 若多了一维（含环境批量维）
            points = points[0]  # 取第一个环境

        num_sensors = len(self._pad_names)  # 传感器（弹性体）数量
        points_per_sensor = self._rows * self._cols  # 每个传感器的点数
        points = points.view(num_sensors, points_per_sensor, 4).clone()  # 重塑为 (传感器, 点, 4) 并复制

        normal_force = points[:, :, 3].clamp(min=0.0)  # 取法向力分量并裁剪到非负
        max_values = normal_force.max(dim=-1).values  # 每个传感器内法向力最大值
        low_mask = max_values < 0.0002  # 最大值过小的传感器掩码
        if bool(low_mask.any().item()):  # 若存在低值传感器
            normal_force[low_mask] /= 0.0008  # 用固定小值归一化这些传感器
        if bool((~low_mask).any().item()):  # 若存在正常传感器
            normal_force[~low_mask] /= max_values[~low_mask].unsqueeze(-1)  # 按各自最大值归一化

        return normal_force.view(num_sensors, self._rows, self._cols)  # 重塑为 (传感器, 行, 列) 热力图

    def update(self, tactile_obs: dict[str, dict[str, torch.Tensor]]) -> None:
        """Update the tactile heatmaps from the latest observation."""
        # 用最新观测更新触觉热力图。
        grids = self._grid_images(tactile_obs)  # 计算热力图网格
        for image, grid in zip(self._images, grids, strict=True):  # 逐传感器更新图像
            image.set_data(grid.numpy())  # 更新图像数据
            image.set_clim(0.0, 1.0)  # 设置色标范围
        self._fig.canvas.draw_idle()  # 空闲时重绘
        self._fig.canvas.flush_events()  # 刷新 GUI 事件


def _print_controls() -> None:
    print("Keyboard teleop controls")  # 打印控制说明标题
    print("  arrows : X / Y")  # 方向键控制 X/Y
    print("  u / j  : Z up / down")  # u/j 控制 Z 升降
    print("  h / k  : roll")  # h/k 控制横滚
    print("  y / g  : pitch")  # y/g 控制俯仰
    print("  b / n  : yaw")  # b/n 控制偏航
    print("  o / p  : gripper open / close")  # o/p 控制夹爪开合
    print("  r      : reset env and zero target pose")  # r 重置环境并清零目标位姿
    print("  q / esc: quit")  # q 或 Esc 退出


def main() -> int:  # noqa: C901
    """Run the modular Franka tactile keyboard teleop loop."""
    # 运行模块化 Franka 触觉键盘遥操作循环。
    parser = argparse.ArgumentParser(  # 参数解析器
        description="DexSuite modular Franka tactile keyboard teleop",  # 描述文本
    )
    parser.add_argument(  # 可选参数：任务名
        "--task",  # 参数名
        default="pick_place_pan",  # 默认任务
        help="DexSuite task name to launch.",  # 帮助说明
    )
    parser.add_argument(  # 可选参数：打印间隔
        "--print-every",  # 参数名
        type=int,  # 整数类型
        default=5,  # 默认每 5 步打印
        help="Print tactile summaries every N environment steps.",  # 帮助说明
    )
    parser.add_argument(  # 可选参数：是否绘图
        "--plot",  # 参数名
        action="store_true",  # 布尔开关
        help="Open a matplotlib window with left/right tactile force maps.",  # 帮助说明
    )
    parser.add_argument(  # 可选参数：渲染模式
        "--render-mode",  # 参数名
        choices=("human", "none"),  # 可选值
        default="human",  # 默认人工查看
        help="Viewer mode for Genesis.",  # 帮助说明
    )
    parser.add_argument(  # 可选参数：可视化模式
        "--vis-mode",  # 参数名
        choices=("visual", "collision"),  # 可选值
        default="visual",  # 默认视觉表面
        help="Genesis surface visualization mode for the robot entities.",  # 帮助说明
    )
    parser.add_argument(  # 可选参数：平移速度
        "--lin-speed",  # 参数名
        type=float,  # 浮点类型
        default=0.10,  # 默认 0.10 米/秒
        help="Target translation speed in meters per second while a key is held.",  # 帮助说明
    )
    parser.add_argument(  # 可选参数：控制频率
        "--control-hz",  # 参数名
        type=int,  # 整数类型
        default=20,  # 默认 20Hz
        help="Environment control rate; physics substeps remain managed by the task/env.",  # 帮助说明
    )
    parser.add_argument(  # 可选参数：旋转速度
        "--ang-speed",  # 参数名
        type=float,  # 浮点类型
        default=1.0,  # 默认 1.0 弧度/秒
        help="Target rotation speed in radians per second while a key is held.",  # 帮助说明
    )
    parser.add_argument(  # 可选参数：绘图间隔
        "--plot-every",  # 参数名
        type=int,  # 整数类型
        default=2,  # 默认每 2 步更新
        help="Update the tactile plot every N steps to avoid UI-induced slowdown.",  # 帮助说明
    )
    args = parser.parse_args()  # 解析参数
    if args.print_every <= 0:  # 打印间隔必须为正
        raise ValueError("--print-every must be > 0")  # 否则报错
    if args.control_hz <= 0:  # 控制频率必须为正
        raise ValueError("--control-hz must be > 0")  # 否则报错
    if args.plot_every <= 0:  # 绘图间隔必须为正
        raise ValueError("--plot-every must be > 0")  # 否则报错

    from pynput import keyboard  # 键盘监听库（按需导入）

    render_mode = None if args.render_mode == "none" else args.render_mode  # none 转为 None，否则保留
    env = _make_env(task=args.task, render_mode=render_mode, control_hz=args.control_hz)  # 创建环境
    env.robot.arm_ent.surface.vis_mode = args.vis_mode  # 设置机械臂表面可视化模式
    env.robot.hand_ent.surface.vis_mode = args.vis_mode  # 设置手部表面可视化模式
    plotter = TactilePlotter() if args.plot else None  # 需要绘图则创建绘图器，否则为空
    device = env.device  # 环境所在设备
    dt = float(getattr(env, "control_dt", 0.05))  # 读取控制步长，缺省 0.05 秒

    trans = {"x": 0.0, "y": 0.0, "z": 0.0}  # 平移轴目标值字典
    rot = {"roll": 0.0, "pitch": 0.0, "yaw": 0.0}  # 旋转轴目标值字典
    running = {"alive": True}  # 运行标志（用字典便于闭包修改）
    reset_requested = {"value": False}  # 重置请求标志

    grip_open = torch.as_tensor(  # 夹爪张开目标：取夹爪 home 关节值
        env.robot.gripper.home_q,  # 夹爪归位关节角
        dtype=torch.float32,  # 浮点类型
        device=device,  # 设备
    ).view(-1)  # 展平为一维
    grip_closed = torch.zeros_like(grip_open)  # 夹爪闭合目标：全零
    grip_target = {"value": grip_open.clone()}  # 当前夹爪目标（默认张开）
    key_axes = {  # 方向键到轴的映射
        keyboard.Key.up: (trans, "x", 1.0),  # 上键：X 正方向
        keyboard.Key.down: (trans, "x", -1.0),  # 下键：X 负方向
        keyboard.Key.left: (trans, "y", 1.0),  # 左键：Y 正方向
        keyboard.Key.right: (trans, "y", -1.0),  # 右键：Y 负方向
    }
    char_axes = {  # 字符键到轴的映射
        "u": (trans, "z", 1.0),  # u 键：Z 正方向
        "j": (trans, "z", -1.0),  # j 键：Z 负方向
        "h": (rot, "roll", 1.0),  # h 键：横滚正方向
        "k": (rot, "roll", -1.0),  # k 键：横滚负方向
        "y": (rot, "pitch", 1.0),  # y 键：俯仰正方向
        "g": (rot, "pitch", -1.0),  # g 键：俯仰负方向
        "b": (rot, "yaw", 1.0),  # b 键：偏航正方向
        "n": (rot, "yaw", -1.0),  # n 键：偏航负方向
    }

    def _set_axis(key, value: float) -> None:  # 按按键设置对应轴的目标值
        axis_spec = key_axes.get(key)  # 先查方向键映射
        if axis_spec is None:  # 未命中则查字符键映射
            axis_spec = char_axes.get(str(getattr(key, "char", "")).lower())  # 取字符并小写后查询
        if axis_spec is None:  # 仍无映射
            return  # 直接返回
        target, axis, sign = axis_spec  # 解包目标字典、轴名、符号
        target[axis] = sign * value  # 设置该轴目标值为符号乘以给定值

    def on_press(key):  # 按键按下回调
        ch = getattr(key, "char", None)  # 读取字符（非字符键为 None）
        if key == keyboard.Key.esc or ch in ("q", "Q"):  # Esc 或 q/Q 键
            running["alive"] = False  # 停止运行
            return False  # 停止监听
        if ch in ("o", "O"):  # o/O 键张开夹爪
            grip_target["value"] = grip_open.clone()  # 目标设为张开
            return None  # 返回
        if ch in ("p", "P"):  # p/P 键闭合夹爪
            grip_target["value"] = grip_closed.clone()  # 目标设为闭合
            return None  # 返回
        if ch in ("r", "R"):  # r/R 键请求重置
            reset_requested["value"] = True  # 标记重置
            return None  # 返回
        _set_axis(key, 1.0)  # 其余键设置对应轴为 1.0
        return None  # 返回

    def on_release(key):  # 按键释放回调
        _set_axis(key, 0.0)  # 对应轴归零

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)  # 创建键盘监听器
    listener.start()  # 启动监听

    try:  # 主循环异常处理
        obs, _ = env.reset()  # 重置环境
        low = torch.as_tensor(env.action_space.low, dtype=torch.float32, device=device)  # 动作空间下限张量
        high = torch.as_tensor(env.action_space.high, dtype=torch.float32, device=device)  # 动作空间上限张量
        total_steps = 0  # 总步数

        _print_controls()  # 打印控制说明

        while running["alive"]:  # 持续运行直到退出
            if reset_requested["value"]:  # 若请求重置
                obs, _ = env.reset()  # 重置环境
                grip_target["value"] = grip_open.clone()  # 夹爪目标复位为张开
                reset_requested["value"] = False  # 清除重置请求

            delta_pos = torch.tensor(  # 计算本步平移增量
                [  # 三个方向分量
                    dt * args.lin_speed * trans["x"],  # X 增量
                    dt * args.lin_speed * trans["y"],  # Y 增量
                    dt * args.lin_speed * trans["z"],  # Z 增量
                ],
                dtype=torch.float32,  # 浮点类型
                device=device,  # 设备
            )
            delta_rpy = torch.tensor(  # 计算本步旋转增量
                [  # 三个角度分量
                    dt * args.ang_speed * rot["roll"],  # 横滚增量
                    dt * args.ang_speed * rot["pitch"],  # 俯仰增量
                    dt * args.ang_speed * rot["yaw"],  # 偏航增量
                ],
                dtype=torch.float32,  # 浮点类型
                device=device,  # 设备
            )

            arm_cmd = torch.cat([delta_pos, delta_rpy], dim=0)  # 拼接平移与旋转为臂指令
            action = torch.cat([arm_cmd, grip_target["value"]], dim=0)  # 拼接臂指令与夹爪目标为完整动作
            action = torch.minimum(torch.maximum(action, low), high)  # 将动作裁剪到上下限内

            obs, reward, _terminated, _truncated, info = env.step(action)  # 执行一步环境
            total_steps += 1  # 总步数加一

            tactile = obs["state"]["gripper"].get("tactile")  # 读取夹爪触觉观测
            if tactile is None:  # 若触觉观测缺失
                raise RuntimeError(  # 抛出运行时错误
                    "gripper tactile observation is missing from obs['state']['gripper']",  # 错误说明
                )

            if total_steps % args.print_every == 0:  # 到达打印间隔
                print(f"step={total_steps:05d} reward={float(reward.reshape(-1)[0]):+.4f}")  # 打印步数与奖励
                print("  " + _pad_summary("left_elastomer", tactile["left_elastomer"]))  # 打印左弹性体摘要
                print("  " + _pad_summary("right_elastomer", tactile["right_elastomer"]))  # 打印右弹性体摘要

            if plotter is not None and total_steps % args.plot_every == 0:  # 到达绘图间隔
                plotter.update(tactile)  # 更新触觉热力图

            if bool(info["needs_reset"].reshape(-1)[0].item()):  # 若环境请求重置
                obs, _ = env.reset()  # 重置环境
                grip_target["value"] = grip_open.clone()  # 夹爪目标复位为张开

        return 0  # 正常退出返回 0
    finally:  # 无论异常与否
        listener.stop()  # 停止监听
        env.close()  # 关闭环境


if __name__ == "__main__":  # 作为主程序执行
    raise SystemExit(main())  # 以主函数返回值作为退出码
