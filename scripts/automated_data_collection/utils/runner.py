"""Shared DexSuite runner for automated data-collection planners."""  # 模块文档字符串：共用采集运行器
# 中文释义：供自动化数据采集规划器共用的 DexSuite 运行器。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import math  # 数学函数
import os  # 操作系统接口
from collections.abc import Callable, Sequence  # 可调用对象与序列抽象基类
from dataclasses import dataclass  # 数据类装饰器
from pathlib import Path  # 路径操作

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算

try:  # 优先以包内路径导入
    from scripts.automated_data_collection.planner import (  # 从包内规划器模块导入
        Planner,  # 规划器基类
        object_pos,  # 物体位置读取
        quat_conj_wxyz,  # 四元数共轭
        quat_mul_wxyz,  # 四元数乘法
        quat_normalize_wxyz,  # 四元数归一化
        rpy_quat_wxyz,  # 欧拉角转四元数
        tcp_pos,  # TCP 位置读取
        tcp_quat,  # TCP 四元数读取
        vec3,  # 三维向量提取
    )  # 结束包内规划器导入
    from scripts.automated_data_collection.utils.keyboard_gripper import (  # 从包内键盘夹爪模块导入
        KeyboardGripperControl,  # 键盘夹爪控制
        add_keyboard_gripper_args,  # 键盘夹爪参数注册
    )  # 结束包内键盘夹爪导入
    from scripts.automated_data_collection.utils.target_noise import (  # 从包内目标扰动模块导入
        TargetNoiseState,  # 目标扰动状态
        add_target_noise_args,  # 目标扰动参数注册
    )  # 结束包内目标扰动导入
except ModuleNotFoundError:  # pragma: no cover - direct file execution fallback.  # 直接运行本文件时的兜底导入
    from planner import (  # type: ignore[no-redef]
        Planner,  # 从本地目录导入规划器基类
        object_pos,  # 从本地目录导入物体位置读取
        quat_conj_wxyz,  # 从本地目录导入四元数共轭
        quat_mul_wxyz,  # 从本地目录导入四元数乘法
        quat_normalize_wxyz,  # 从本地目录导入四元数归一化
        rpy_quat_wxyz,  # 从本地目录导入欧拉角转四元数
        tcp_pos,  # 从本地目录导入 TCP 位置读取
        tcp_quat,  # 从本地目录导入 TCP 四元数读取
        vec3,  # 从本地目录导入三维向量提取
    )  # 结束本地规划器导入
    from utils.keyboard_gripper import (  # type: ignore[no-redef]
        KeyboardGripperControl,  # 从本地目录导入键盘夹爪控制
        add_keyboard_gripper_args,  # 从本地目录导入键盘夹爪参数注册
    )  # 结束本地键盘夹爪导入
    from utils.target_noise import (  # type: ignore[no-redef]
        TargetNoiseState,  # 从本地目录导入目标扰动状态
        add_target_noise_args,  # 从本地目录导入目标扰动参数注册
    )  # 结束本地目标扰动导入
from dexsuite.utils.orientation_utils import quat_to_rotmat_wxyz_torch  # 四元数转旋转矩阵

UMI_OPEN_Q = (0.040, -0.040)  # UMI 夹爪全开时的两指关节目标值
UMI_CUBE_CLOSE_Q = (0.0, 0.0)  # UMI 夹爪夹住立方体时的两指关节目标值


@dataclass(frozen=True)  # 冻结数据类：切片不可变
class ActionSlices:  # 扁平动作向量分段
    """Slices for the flat DexSuite action vector."""  # 文档字符串：动作向量切片
    # 中文释义：扁平 DexSuite 动作向量的分段切片。

    total_dim: int  # 动作总维度
    arm: slice  # 机械臂动作切片
    gripper: slice  # 夹爪动作切片


class ArmTargetFilter:  # 机械臂目标平滑滤波器
    """Smooth the commanded TCP target before it is sent to the pose controller."""  # 文档字符串：平滑 TCP 目标
    # 中文释义：在把 TCP 目标发送给位姿控制器前对其进行平滑。

    def __init__(self, args: argparse.Namespace, initial_pos: torch.Tensor) -> None:  # 创建每回合目标滤波器
        """Create a per-episode target filter."""  # 文档字符串：创建目标滤波器
        # 中文释义：创建每个回合独立的目标滤波器。
        self.args = args  # 保存参数
        self.pos = initial_pos.detach().clone()  # 初始滤波位置

    def target(  # 计算发送给控制器的目标
        self,  # 实例自身
        planned_target: torch.Tensor,  # 规划目标
        current_pos: torch.Tensor,  # 当前控制点位置
        *,  # 以下为仅关键字参数
        control_arm: bool,  # 是否控制机械臂
    ) -> torch.Tensor:  # 返回平滑后目标
        """Return the target to send to the arm controller."""  # 文档字符串：返回发送目标
        # 中文释义：返回发送给机械臂控制器的目标。
        if not control_arm:  # 不控制机械臂
            self.pos = planned_target.detach().clone()  # 直接采用规划目标
            return planned_target  # 返回规划目标
        if self.args.arm_mode != "smooth":  # 非 smooth 模式
            self.pos = planned_target.detach().clone()  # 直接采用规划目标
            return planned_target  # 返回规划目标

        error = planned_target - current_pos  # 计算规划目标相对当前位置的误差
        desired = planned_target + float(self.args.smooth_error_lead) * error  # 加前馈超前量
        delta = desired - self.pos  # 相对当前滤波位置的增量
        dist = torch.linalg.norm(delta)  # 增量距离
        max_step = float(self.args.smooth_max_step)  # 单步最大步长
        if bool(dist > max_step):  # 增量超限
            delta = delta * (max_step / torch.clamp(dist, min=1e-6))  # 按比例限幅
        alpha = float(max(0.0, min(1.0, self.args.smooth_alpha)))  # 平滑系数
        self.pos = self.pos + alpha * delta  # 低通更新滤波位置
        return self.pos.detach().clone()  # 返回滤波后的位置


@dataclass(frozen=True)  # 冻结数据类：变换不可变
class TcpToWristFrame:  # TCP 到手腕的固定变换
    """Fixed episode-local transform used to command wrist targets from TCP targets."""  # 文档字符串：TCP 转手腕变换
    # 中文释义：回合内固定的坐标系变换，用于把 TCP 目标换算成手腕目标。

    wrist_origin_pos: torch.Tensor  # 复位时手腕原点位置
    wrist_origin_quat: torch.Tensor  # 复位时手腕原点四元数
    tcp_from_wrist_pos: torch.Tensor  # TCP 相对手腕的位置偏移
    tcp_from_wrist_quat: torch.Tensor  # TCP 相对手腕的姿态偏移

    @classmethod  # 类方法装饰器
    def from_obs(cls, obs: dict, device: torch.device) -> TcpToWristFrame:  # 由复位观测构建变换
        """Build the wrist-to-TCP transform from the reset observation."""  # 文档字符串：构建手腕到 TCP 变换
        # 中文释义：从复位观测构建手腕到 TCP 的变换。
        wrist_pos = _eef_pos(obs, device)  # 读取手腕（末端）位置
        wrist_quat = _eef_quat(obs, device)  # 读取手腕四元数
        tcp_world_pos = tcp_pos(obs).to(device)  # 读取 TCP 世界位置
        tcp_world_quat = tcp_quat(obs, device)  # 读取 TCP 世界四元数
        wrist_rot = quat_to_rotmat_wxyz_torch(wrist_quat)  # 手腕四元数转旋转矩阵
        tcp_from_wrist_pos = (  # 计算 TCP 相对手腕的局部位置
            wrist_rot.transpose(-1, -2)  # 旋转矩阵转置
            .matmul(  # 与位置差相乘
                (tcp_world_pos - wrist_pos).unsqueeze(-1),  # 世界系下的 TCP 相对手腕向量
            )  # 结束矩阵乘法
            .squeeze(-1)  # 去掉最后维度
        )  # 结束 TCP 局部位置计算
        tcp_from_wrist_quat = quat_normalize_wxyz(  # 计算 TCP 相对手腕的局部姿态
            quat_mul_wxyz(quat_conj_wxyz(wrist_quat), tcp_world_quat),  # 手腕姿态共轭乘 TCP 姿态
        )  # 结束 TCP 局部姿态计算
        return cls(  # 构造并返回变换
            wrist_origin_pos=wrist_pos.detach().clone(),  # 手腕原点位置
            wrist_origin_quat=wrist_quat.detach().clone(),  # 手腕原点四元数
            tcp_from_wrist_pos=tcp_from_wrist_pos.detach().clone(),  # TCP 相对位置
            tcp_from_wrist_quat=tcp_from_wrist_quat.detach().clone(),  # TCP 相对姿态
        )  # 结束变换构造

    def wrist_target(  # 计算手腕目标位姿
        self,  # 实例自身
        tcp_target_pos: torch.Tensor,  # TCP 目标位置
        tcp_target_quat: torch.Tensor,  # TCP 目标姿态
    ) -> tuple[torch.Tensor, torch.Tensor]:  # 返回手腕位置与四元数
        """Return the wrist pose that places the TCP at the requested pose."""  # 文档字符串：返回手腕目标
        # 中文释义：返回使 TCP 到达目标位姿所需的手腕位姿。
        wrist_quat = quat_normalize_wxyz(  # 计算手腕目标四元数
            quat_mul_wxyz(  # 姿态合成
                quat_normalize_wxyz(tcp_target_quat),  # TCP 目标姿态
                quat_conj_wxyz(self.tcp_from_wrist_quat),  # 抵消 TCP 相对手腕姿态
            ),  # 结束姿态合成
        )  # 结束手腕四元数计算
        wrist_rot = quat_to_rotmat_wxyz_torch(wrist_quat)  # 手腕目标四元数转旋转矩阵
        wrist_pos = tcp_target_pos - wrist_rot.matmul(  # 计算手腕目标位置
            self.tcp_from_wrist_pos.unsqueeze(-1),  # 旋转后的 TCP 相对手腕向量
        ).squeeze(-1)  # 去掉最后维度
        return wrist_pos, wrist_quat  # 返回手腕位置与四元数


class GripperProfile:  # 夹爪配置类
    """Map scalar open-close commands to a hand action vector."""  # 文档字符串：标量开合映射为动作
    # 中文释义：把标量开合指令映射为手部动作向量。

    def __init__(self, *, env, gripper_name: str, task_name: str) -> None:  # 由环境创建夹爪配置
        """Create a gripper profile from the initialized DexSuite env."""  # 文档字符串：创建夹爪配置
        # 中文释义：从已初始化的 DexSuite 环境创建夹爪配置。
        self.env = env  # 保存环境
        self.device = env.device  # 保存设备
        self.hand_ctrl = env.robot.hand_ctrl  # 手部控制器
        self.name = gripper_name.lower()  # 夹爪名称（小写）
        self.task = task_name.lower()  # 任务名称（小写）
        self.dim = int(self.hand_ctrl.action_space().shape[0])  # 手部动作维度
        self.open_q = _open_q(env.robot.gripper, self.dim, self.device)  # 全开关节值
        self.close_q = _closed_q(env.robot.gripper, self.dim, self.device)  # 全闭关节值
        self._control_links = _control_links(env.robot.gripper, env.robot.hand_ent)  # 触觉控制连杆
        if self.name in ("umi", "franka_umi_tacticle") and self.dim == 2:  # 若为 UMI 二指夹爪
            self.open_q = torch.tensor(  # 覆盖全开关节值
                UMI_OPEN_Q, dtype=torch.float32, device=self.device  # 使用 UMI 全开常量
            )  # 结束全开关节张量构造
            self.close_q = torch.tensor(  # 覆盖全闭关节值
                UMI_CUBE_CLOSE_Q,  # 使用 UMI 夹立方体常量
                dtype=torch.float32,  # float32 类型
                device=self.device,  # 设备
            )  # 结束全闭关节张量构造

    @property  # 只读属性装饰器
    def is_umi(self) -> bool:  # 是否为 UMI 平行夹爪
        """Whether this profile is the UMI parallel gripper."""  # 文档字符串：是否 UMI 夹爪
        # 中文释义：该配置是否为 UMI 平行夹爪。
        return self.name in ("umi", "franka_umi_tacticle") and self.dim == 2  # 名称与维度同时满足

    def action(self, alpha: float) -> torch.Tensor:  # 由 alpha 生成夹爪动作
        """Return a gripper action in the controller action convention."""  # 文档字符串：返回夹爪动作
        # 中文释义：返回符合控制器动作约定的夹爪动作。
        a = float(max(0.0, min(1.0, alpha)))  # 钳制 alpha 到 [0,1]
        q = torch.lerp(self.open_q, self.close_q, a)  # 在全开与全闭之间插值
        return _joint_position_action(self.hand_ctrl, q)  # 转为关节位置动作

    def control_pos(self, obs: dict) -> torch.Tensor:  # 读取控臂用位置
        """Return the observed TCP position used for arm control."""  # 文档字符串：返回控臂位置
        # 中文释义：返回用于机械臂控制的观测位置。
        if self._control_links:  # 存在触觉控制连杆
            positions = [  # 读取各连杆位置
                vec3(link.get_pos(), self.device) for link in self._control_links  # 每个连杆位置转三维
            ]  # 结束连杆位置列表
            return torch.stack(positions, dim=0).mean(dim=0)  # 取多连杆平均位置
        return tcp_pos(obs)  # 否则用 TCP 位置

    def tcp_target_for_control_target(  # 控制点目标转 TCP 目标
        self,  # 实例自身
        obs: dict,  # 观测字典
        control_target: torch.Tensor,  # 控制点目标
    ) -> torch.Tensor:  # 返回 TCP 目标
        """Return the TCP target that places the controlled point at a target."""  # 文档字符串：控制点转 TCP
        # 中文释义：返回使控制点到达目标所需的 TCP 目标。
        if not self._control_links:  # 无触觉控制连杆
            return control_target  # 控制点即 TCP，直接返回
        current_tcp = tcp_pos(obs).to(control_target.device)  # 当前 TCP 位置
        current_control = self.control_pos(obs).to(control_target.device)  # 当前控制点位置
        return control_target + current_tcp - current_control  # 补偿 TCP 与控制点偏移

    def capture_detected(self, obs: dict) -> bool:  # 判断是否夹住立方体
        """Return whether the gripper state indicates a cube between UMI pads."""  # 文档字符串：检测夹取
        # 中文释义：判断夹爪状态是否表明 UMI 指垫间已夹住立方体。
        if not self.is_umi:  # 非 UMI 夹爪
            return True  # 直接返回已夹取
        qpos = _gripper_qpos(obs)  # 读取夹爪关节位置
        if qpos.numel() < 2:  # 关节不足两个
            return False  # 判定未夹取
        opening_each_side = min(float(qpos[0]), float(-qpos[1]))  # 两侧开度取较小值
        return 0.007 < opening_each_side < 0.035  # 开度落在夹持区间内


def make_parser(planner_cls: type[Planner]) -> argparse.ArgumentParser:  # 创建共用参数解析器
    """Create the shared automated data-collection parser."""  # 文档字符串：创建共用解析器
    # 中文释义：创建共用的自动化数据采集参数解析器。
    parser = argparse.ArgumentParser(description=planner_cls.__doc__)  # 用规划器文档作为说明
    parser.add_argument("--task", default=planner_cls.task)  # 任务名参数
    parser.add_argument("--manipulator", default="franka")  # 机械臂参数
    parser.add_argument("--gripper", default="umi")  # 夹爪参数
    parser.add_argument("--episodes", type=int, default=10)  # 回合数参数
    parser.add_argument("--max-attempts", type=int, default=None)  # 最大尝试次数参数
    parser.add_argument("--max-steps", type=int, default=800)  # 最大步数参数
    parser.add_argument("--control-hz", type=int, default=20)  # 控制频率参数
    parser.add_argument("--render-mode", type=_parse_render_mode, default=None)  # 渲染模式参数
    parser.add_argument("--viewer", action="store_true")  # 是否弹窗查看
    parser.add_argument("--visualize-tcp", action="store_true")  # 是否可视化 TCP
    parser.add_argument(  # 相机列表参数
        "--cameras",  # 参数名：相机列表
        type=_parse_cameras,  # 自定义解析
        default=_parse_cameras("front,wrist,right_side"),  # 默认三台相机
    )  # 结束相机参数注册
    parser.add_argument("--modalities", type=_parse_modalities, default=("rgb",))  # 模态参数
    parser.add_argument("--video-out", type=Path, default=None)  # 视频输出路径
    parser.add_argument("--video-camera", default=None)  # 视频相机
    parser.add_argument("--video-every", type=int, default=1)  # 视频采样间隔
    parser.add_argument("--dataset-root", type=Path, default=None)  # 数据集根目录
    parser.add_argument("--save-all", action="store_true")  # 是否保存所有回合
    parser.add_argument("--no-record", action="store_true")  # 是否禁用记录
    parser.add_argument("--dry-run", action="store_true")  # 是否空跑测试
    parser.add_argument("--print-every", type=int, default=50)  # 打印间隔
    parser.add_argument(  # 机械臂模式参数
        "--arm-mode",  # 参数名：机械臂模式
        choices=("open_loop", "closed_loop", "smooth"),  # 三种模式
        default="closed_loop",  # 默认闭环
        help=(  # 帮助文本（多行）
            "open_loop sends Robotics Toolbox trajectory samples directly; "  # 开环直接发送轨迹采样
            "closed_loop re-servoes each sample with --pos-gain; "  # 闭环按增益重新伺服
            "smooth rate-limits a filtered target."  # 平滑模式对滤波目标限速
        ),  # 结束帮助文本
    )  # 结束机械臂模式参数注册
    parser.add_argument("--pos-gain", type=float, default=5.0)  # 位置增益
    parser.add_argument("--max-pos-action", type=float, default=0.35)  # 最大位置动作
    parser.add_argument("--arm-smoothing", type=float, default=0.0)  # 机械臂平滑系数
    parser.add_argument(  # 平滑模式单步最大步长
        "--smooth-max-step",  # 参数名：平滑模式单步最大步长
        type=float,  # 参数类型为浮点
        default=0.010,  # 默认 0.010 米
        help="Maximum TCP target motion per control step in --arm-mode smooth.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 平滑模式低通系数
        "--smooth-alpha",  # 参数名：平滑低通系数
        type=float,  # 参数类型为浮点
        default=0.75,  # 默认 0.75
        help="Low-pass blend for each rate-limited smooth target step.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 平滑模式超前量
        "--smooth-error-lead",  # 参数名：平滑模式超前量
        type=float,  # 参数类型为浮点
        default=0.20,  # 默认 0.20
        help="Small tracking lead added in --arm-mode smooth.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument("--rtb-blend-time", type=float, default=0.20)  # 轨迹融合时间
    parser.add_argument("--move-steps", type=int, default=120)  # 移动步数
    parser.add_argument("--grip-steps", type=int, default=32)  # 夹取步数
    parser.add_argument("--release-steps", type=int, default=24)  # 松开步数
    parser.add_argument("--motion-tolerance", type=float, default=0.020)  # 运动容差
    parser.add_argument("--grasp-height", type=float, default=0.0)  # 抓取高度
    parser.add_argument("--lift-height", type=float, default=0.260)  # 抬升高度
    parser.add_argument("--grasp-retries", type=int, default=2)  # 抓取重试次数
    parser.add_argument("--tool-roll-deg", type=float, default=0.0)  # 工具滚转角（度）
    parser.add_argument("--tool-pitch-deg", type=float, default=0.0)  # 工具俯仰角（度）
    parser.add_argument("--tool-yaw-deg", type=float, default=0.0)  # 工具偏航角（度）
    add_target_noise_args(parser)  # 注册目标扰动参数
    parser.add_argument(  # 夹爪模式参数
        "--gripper-mode",  # 参数名：夹爪模式
        choices=("auto", "manual", "keyboard"),  # 三种模式
        default="auto",  # 默认自动
        help=(  # 帮助文本（多行）
            "auto follows the scripted profile; manual sends --manual-gripper-q; "  # 自动或手动模式说明
            "keyboard replaces the gripper slice from o/p input."  # 键盘模式说明
        ),  # 结束帮助文本
    )  # 结束夹爪模式参数注册
    add_keyboard_gripper_args(parser, include_mode=False)  # 注册键盘夹爪参数（不含模式）
    parser.add_argument("--manual-gripper-q", type=float, nargs="+", default=None)  # 手动夹爪关节值
    return parser  # 返回解析器


def run_collection(  # noqa: C901, PLR0912, PLR0915  # 运行采集主流程
    planner_cls: type[Planner],  # 规划器类
    argv: Sequence[str] | None = None,  # 可选命令行参数
) -> int:  # 返回退出码
    """Run one automated data-collection planner."""  # 文档字符串：运行一个采集规划器
    # 中文释义：运行一个自动化数据采集规划器。
    args = make_parser(planner_cls).parse_args(None if argv is None else list(argv))  # 解析命令行参数
    if args.viewer:  # 若需要弹窗查看
        args.render_mode = "human"  # 渲染模式设为 human
    os.environ.setdefault(  # 按渲染模式设置 OpenGL 平台
        "PYOPENGL_PLATFORM", "glx" if args.render_mode == "human" else "egl"  # human 用 glx，否则 egl
    )  # 结束 OpenGL 平台设置
    _tune_args(args)  # 按任务微调参数

    env = _make_env(args)  # 创建环境
    logger = None  # 记录器初始为空
    keyboard_gripper = KeyboardGripperControl.from_args(args)  # 创建键盘夹爪控制
    try:  # 主运行流程
        keyboard_gripper.start()  # 启动键盘监听
        obs, _info = env.reset()  # 重置环境
        video_frames: list[np.ndarray] | None = (  # 视频帧列表（可选）
            [] if args.video_out is not None else None  # 有输出路径时初始化为空列表
        )  # 结束视频帧列表初始化
        if env.horizon is not None and int(args.max_steps) > int(env.horizon):  # 步数超环境上限
            env.horizon = int(args.max_steps)  # 放宽环境步数上限
        slices = _action_slices(env)  # 获取动作切片
        profile = GripperProfile(  # 创建夹爪配置
            env=env, gripper_name=args.gripper, task_name=args.task  # 环境、夹爪名、任务名
        )  # 结束夹爪配置构造
        low = torch.as_tensor(  # 动作下界张量
            env.action_space.low, dtype=torch.float32, device=env.device  # 取自动作空间
        )  # 结束动作下界张量构造
        high = torch.as_tensor(  # 动作上界张量
            env.action_space.high, dtype=torch.float32, device=env.device  # 取自动作空间
        )  # 结束动作上界张量构造
        manual_gripper = _manual_gripper_action(  # 计算手动夹爪动作
            args,  # 参数
            slices=slices,  # 切片
            low=low,  # 下界
            high=high,  # 上界
            device=env.device,  # 设备
        )  # 结束手动夹爪动作计算
        if manual_gripper is not None:  # 存在手动夹爪动作
            compact = ",".join(f"{float(v):.4f}" for v in manual_gripper)  # 格式化为字符串
            print(f"manual_gripper_action=({compact})")  # 打印手动夹爪动作

        if args.dry_run:  # 空跑测试模式
            plan = planner_cls(args, profile).plan(obs)  # 构建规划
            print(  # 打印任务与维度信息
                f"task={args.task} gripper={args.gripper} action_dim={slices.total_dim}"  # 格式化任务与维度
            )  # 结束打印
            print(f"planner={planner_cls.__name__} first_primitive={plan.current_name}")  # 打印首个原语
            return 0  # 返回成功

        if not args.no_record:  # 若需要记录
            from dexsuite.utils.lerobot_logger import LeRobotLogger  # 导入记录器

            logger = LeRobotLogger(task=args.task, env=env, root_dir=args.dataset_root)  # 创建记录器

        max_attempts = args.max_attempts or max(args.episodes, args.episodes * 5)  # 最大尝试次数
        successes = 0  # 成功计数
        attempts = 0  # 尝试计数
        dropped = 0  # 丢弃计数
        saved = 0  # 已保存计数
        while successes < args.episodes and attempts < max_attempts:  # 主回合循环
            episode_idx = attempts  # 回合编号
            if attempts > 0:  # 非首个回合
                obs, _info = env.reset()  # 重置环境
            attempts += 1  # 尝试计数加一
            planner = planner_cls(args, profile)  # 创建规划器实例
            plan = planner.plan(obs)  # 构建规划
            target_quat = _target_orientation(obs, args, env.device)  # 目标姿态
            control_frame = TcpToWristFrame.from_obs(obs, env.device)  # 构建坐标系变换
            arm_filter = ArmTargetFilter(args, planner.control_pos(obs).to(env.device))  # 创建目标滤波器
            target_noise = TargetNoiseState.from_args(args, episode=episode_idx)  # 创建目标扰动
            prev_action = None  # 上一动作初始为空
            print(  # 打印回合信息
                f"episode={episode_idx} planner={planner_cls.__name__} "  # 回合与规划器名
                f"plan_start={plan.current_name} move_steps={args.move_steps} "  # 起始原语与移动步数
                f"grip_steps={args.grip_steps}",  # 夹取步数
            )  # 结束回合信息打印

            for step_idx in range(args.max_steps):  # 步循环
                primitive_name = plan.current_name  # 当前原语名
                control_pos = planner.control_pos(obs).to(env.device)  # 当前控制点位置
                command = plan.command(obs, current_pos=control_pos)  # 获取规划指令
                target = command.target.to(env.device)  # 指令目标
                target = target_noise.apply(target, primitive_name, final=plan.done)  # 施加目标扰动
                action_target = arm_filter.target(  # 滤波平滑目标
                    target,  # 原始目标
                    control_pos,  # 当前控制点
                    control_arm=command.control_arm,  # 是否控臂
                )  # 结束目标滤波调用
                effective_grip_alpha = command.grip  # 有效夹爪值
                action = _make_action(  # 构造动作
                    obs=obs,  # 观测
                    target=action_target,  # 目标
                    target_quat=target_quat,  # 目标姿态
                    control_frame=control_frame,  # 坐标系变换
                    grip_alpha=command.grip,  # 夹爪值
                    gripper=profile,  # 夹爪配置
                    slices=slices,  # 切片
                    low=low,  # 下界
                    high=high,  # 上界
                    control_current=control_pos,  # 控制点位置
                    tcp_target_for_control_target=planner.tcp_target_for_control_target,  # 目标转换
                    arm_mode=args.arm_mode,  # 机械臂模式
                    pos_gain=args.pos_gain,  # 位置增益
                    max_pos_action=args.max_pos_action,  # 最大位置动作
                    control_arm=command.control_arm,  # 是否控臂
                )  # 结束动作构造
                if command.control_arm:  # 若控臂
                    action = _smooth_arm_action(  # 对机械臂动作做平滑
                        action, prev_action, slices.arm, args.arm_smoothing  # 动作、上一动作、切片、系数
                    )  # 结束机械臂动作平滑
                if manual_gripper is not None:  # 手动夹爪模式
                    action = action.clone()  # 克隆动作
                    action[slices.gripper] = manual_gripper  # 覆盖夹爪切片
                elif keyboard_gripper.enabled:  # 键盘夹爪模式
                    action = action.clone()  # 克隆动作
                    effective_grip_alpha = keyboard_gripper.alpha_for_step(command.grip)  # 读取键盘夹爪值
                    action[slices.gripper] = profile.action(effective_grip_alpha)  # 覆盖夹爪切片
                with torch.no_grad():  # 关闭梯度以加速
                    next_obs, reward, terminated, truncated, info = env.step(action)  # 环境执行一步
                if (  # 需要采样视频帧
                    video_frames is not None  # 视频帧列表存在
                    and step_idx % max(1, args.video_every) == 0  # 按间隔采样
                ):  # 结束视频采样条件
                    frame = _capture_video_frame(env, args.video_camera)  # 抓取帧
                    if frame is not None:  # 帧有效
                        video_frames.append(frame)  # 追加帧
                prev_action = action.detach().clone()  # 缓存上一动作

                if logger is not None:  # 记录器存在
                    logger.add_step_pre(  # 记录一步
                        obs_before=obs,  # 步前观测
                        action=action,  # 动作
                        reward=reward,  # 奖励
                        terminated=terminated,  # 是否终止
                        truncated=truncated,  # 是否截断
                        info=info,  # 附加信息
                    )  # 结束步前记录

                success = bool(  # 提取成功标志
                    torch.as_tensor(info.get("success", False)).reshape(-1)[0]  # 读取并展平成功布尔值
                )  # 结束成功标志提取
                is_done = bool(torch.as_tensor(terminated).reshape(-1)[0]) or bool(  # 是否结束（终止或截断）
                    torch.as_tensor(truncated).reshape(-1)[0],  # 读取截断标志
                )  # 结束结束标志判断
                if step_idx % max(1, args.print_every) == 0:  # 按间隔打印
                    sample_err = float(torch.linalg.norm(control_pos - target))  # 采样点误差
                    goal_err = float(  # 目标点误差
                        torch.linalg.norm(control_pos - command.goal.to(env.device))  # 控制点到终点的距离
                    )  # 结束目标点误差计算
                    print(  # 打印步信息
                        f"episode={episode_idx} step={step_idx} primitive={primitive_name} "  # 回合/步/原语
                        f"sample_err={sample_err:.4f} goal_err={goal_err:.4f} "  # 采样与目标误差
                        f"grip={effective_grip_alpha:.3f} capture={profile.capture_detected(obs)} "  # 夹爪与夹取状态
                        f"success={success} reward={float(torch.as_tensor(reward).reshape(-1)[0]):+.4f}"  # 成功与奖励
                        f"{_task_summary(args.task, obs)}",  # 任务摘要
                    )  # 结束步信息打印

                obs = next_obs  # 更新观测
                if success:  # 若成功
                    successes += 1  # 成功计数加一
                    if logger is not None:  # 记录器存在
                        logger.save_episode()  # 保存回合
                        saved += 1  # 保存计数加一
                        print(f"episode={episode_idx} saved success")  # 打印保存成功
                    else:  # 无记录器
                        print(f"episode={episode_idx} success")  # 打印成功
                    break  # 跳出步循环
                if is_done or plan.done:  # 若结束或规划完成
                    if logger is not None and args.save_all:  # 保存所有回合
                        logger.save_episode()  # 保存回合
                        saved += 1  # 保存计数加一
                    elif logger is not None:  # 否则清空缓冲
                        logger.clear_buffer()  # 清空缓冲
                    dropped += 1  # 丢弃计数加一
                    print(f"episode={episode_idx} dropped terminal_or_plan_done")  # 打印丢弃原因
                    break  # 跳出步循环
            else:  # 步循环未因 break 退出（达 max_steps）
                if logger is not None and args.save_all:  # 保存所有回合
                    logger.save_episode()  # 保存回合
                    saved += 1  # 保存计数加一
                elif logger is not None:  # 否则清空缓冲
                    logger.clear_buffer()  # 清空缓冲
                dropped += 1  # 丢弃计数加一
                print(f"episode={episode_idx} dropped max_steps")  # 打印丢弃原因

        if logger is not None:  # 记录器存在
            print(  # 打印完成统计（含数据集目录）
                f"done saved={saved} successes={successes} dropped={dropped} attempts={attempts} root={logger.dataset_dir}"  # 完成统计与数据集目录
            )  # 结束完成统计打印
        else:  # 无记录器
            print(  # 打印完成统计（未记录）
                f"done no_record=True successes={successes} dropped={dropped} attempts={attempts}"  # 未记录时的完成统计
            )  # 结束完成统计打印
        if video_frames is not None and args.video_out is not None:  # 需要保存视频
            fps = float(args.control_hz) / float(max(1, args.video_every))  # 计算帧率
            _save_video(args.video_out, video_frames, fps=fps)  # 保存视频
        return 0  # 返回成功
    finally:  # 无论成功失败都要清理
        if logger is not None:  # 记录器存在
            logger.close()  # 关闭记录器
        keyboard_gripper.close()  # 关闭键盘监听
        env.close()  # 关闭环境


def _parse_cameras(value: str) -> list[str] | None:  # 解析相机列表参数
    if value.strip().lower() in {"none", "off", "false"}:  # 禁用相机
        return None  # 返回空
    cameras = [part.strip() for part in value.split(",") if part.strip()]  # 解析相机列表
    if not cameras:  # 列表为空
        raise argparse.ArgumentTypeError("camera list cannot be empty")  # 报错
    return cameras  # 返回相机列表


def _parse_modalities(value: str) -> tuple[str, ...]:  # 解析模态列表参数
    modalities = tuple(part.strip() for part in value.split(",") if part.strip())  # 解析模态元组
    if not modalities:  # 元组为空
        raise argparse.ArgumentTypeError("modality list cannot be empty")  # 报错
    return modalities  # 返回模态元组


def _parse_render_mode(value: str) -> str | None:  # 解析渲染模式参数
    value = value.strip().lower()  # 归一化渲染模式字符串
    if value in {"none", "off", "false"}:  # 禁用渲染
        return None  # 返回空
    if value not in {"human", "rgb_array"}:  # 非法值
        raise argparse.ArgumentTypeError(  # 报错
            "render mode must be human, rgb_array, or none"  # 合法渲染模式说明
        )  # 结束报错
    return value  # 返回渲染模式


def _tune_args(args: argparse.Namespace) -> None:  # 按任务微调参数
    if args.task.lower() == "reach":  # reach 任务
        if args.move_steps == 120:  # 默认步数未改
            args.move_steps = 60  # 调整为 60
        if args.max_steps == 800:  # 默认最大步数未改
            args.max_steps = 100  # 调整为 100
        args.motion_tolerance = min(args.motion_tolerance, 0.020)  # 收紧运动容差
    if args.task.lower() == "lift":  # lift 任务
        args.move_steps = max(args.move_steps, 120)  # 移动步数下限 120
        args.grip_steps = max(args.grip_steps, 32)  # 夹取步数下限 32
        args.lift_height = max(args.lift_height, 0.260)  # 抬升高度下限 0.26
        args.motion_tolerance = min(args.motion_tolerance, 0.020)  # 收紧运动容差
        if args.arm_mode == "smooth":  # 平滑模式
            args.move_steps = max(args.move_steps, 200)  # 移动步数下限 200
            args.rtb_blend_time = max(args.rtb_blend_time, 0.70)  # 融合时间下限 0.7
            args.max_pos_action = min(args.max_pos_action, 0.080)  # 位置动作上限 0.08


def _make_env(args: argparse.Namespace):  # 按参数创建 DexSuite 环境
    import dexsuite as ds  # 导入 DexSuite

    return ds.make(  # 创建环境
        args.task,  # 任务名
        robot=ds.options.RobotOptions(  # 机器人选项
            type_of_robot="single",  # 单臂类型
            visualize_tcp=bool(args.visualize_tcp),  # 是否可视化 TCP
            single=ds.options.ArmOptions(  # 单臂选项
                manipulator=args.manipulator,  # 机械臂
                gripper=args.gripper,  # 夹爪
                manipulator_controller=ds.options.ControllerOptions(  # 机械臂控制器
                    name="osc_pose_abs_quat",  # 控制器名
                    config={  # 控制器配置
                        "normalized": False,  # 不归一化
                        "clip": False,  # 不裁剪
                        "lin_range": [1.5, 1.0, 1.0],  # 线速度范围
                        "mink_substeps": 12,  # Mink 子步数
                        "position_cost": 4.0,  # 位置代价
                        "orientation_cost": 0.3,  # 姿态代价
                        "posture_cost": 0.02,  # 姿态保持代价
                        "damping_cost": 0.004,  # 阻尼代价
                        "max_joint_step": 0.08,  # 最大关节步长
                        "pos_tol": 0.001,  # 位置容差
                        "rot_tol": 0.001,  # 姿态容差
                    },  # 结束控制器配置字典
                ),  # 结束机械臂控制器选项
                gripper_controller=ds.options.ControllerOptions(  # 夹爪控制器
                    name="joint_position",  # 关节位置控制器
                    config={"normalized": True, "clip": False},  # 归一化、不裁剪
                ),  # 结束夹爪控制器选项
            ),  # 结束单臂选项
        ),  # 结束机器人选项
        sim=ds.options.SimOptions(control_hz=args.control_hz, n_envs=1),  # 仿真选项
        render_mode=args.render_mode,  # 渲染模式
        cameras=args.cameras,  # 相机列表
        modalities=args.modalities,  # 模态
    )  # 结束环境创建


def _open_q(model, dim: int, device: torch.device) -> torch.Tensor:  # 读取夹爪全开关节值
    q = getattr(model, "open_q", None)  # 读取 open_q 属性
    if q is None:  # 无 open_q
        q = getattr(model, "home_q", None)  # 退回 home_q
    if q is None:  # 均无
        return torch.zeros(dim, dtype=torch.float32, device=device)  # 返回全零
    q_tensor = torch.as_tensor(q, dtype=torch.float32, device=device).reshape(-1)  # 转为张量
    if q_tensor.numel() != dim:  # 维度不符
        return torch.zeros(dim, dtype=torch.float32, device=device)  # 返回全零
    return q_tensor  # 返回关节值


def _closed_q(model, dim: int, device: torch.device) -> torch.Tensor:  # 读取夹爪全闭关节值
    q = getattr(model, "closed_q", None)  # 读取 closed_q 属性
    if q is None:  # 无 closed_q
        return torch.zeros(dim, dtype=torch.float32, device=device)  # 返回全零
    q_tensor = torch.as_tensor(q, dtype=torch.float32, device=device).reshape(-1)  # 转为张量
    if q_tensor.numel() != dim:  # 维度不符
        return torch.zeros(dim, dtype=torch.float32, device=device)  # 返回全零
    return q_tensor  # 返回关节值


def _control_links(model, hand_ent) -> tuple:  # 读取触觉控制连杆
    link_by_name = {str(link.name): link for link in getattr(hand_ent, "links", ())}  # 建立连杆名到连杆映射
    return tuple(  # 返回触觉连杆元组
        link_by_name[name]  # 按名取连杆
        for name in (  # 遍历触觉连杆名
            str(item) for item in tuple(getattr(model, "tactile_links", ()) or ())  # 读取触觉连杆配置
        )  # 结束连杆名生成器
        if name in link_by_name  # 仅保留存在的连杆
    )  # 结束连杆元组构造


def _joint_position_action(hand_ctrl, q_target: torch.Tensor) -> torch.Tensor:  # 构造关节位置动作
    if not bool(getattr(hand_ctrl, "normalized", False)):  # 控制器未归一化
        return q_target  # 直接返回目标关节值
    lo = getattr(hand_ctrl, "_lo_1d", None)  # 读取关节下界
    hi = getattr(hand_ctrl, "_hi_1d", None)  # 读取关节上界
    if lo is None or hi is None:  # 上下界缺失
        raise RuntimeError("joint_position limits are not initialized.")  # 报错
    lo = lo.to(dtype=torch.float32, device=q_target.device)  # 下界转 float32
    hi = hi.to(dtype=torch.float32, device=q_target.device)  # 上界转 float32
    span = torch.clamp(hi - lo, min=1e-6)  # 关节行程（防除零）
    return (2.0 * (q_target - lo) / span - 1.0).clamp(-1.0, 1.0)  # 归一化到 [-1,1]


def _action_slices(env) -> ActionSlices:  # 从环境动作布局提取切片
    layout = getattr(getattr(env, "robot", None), "_layout", None)  # 读取动作布局
    if layout is None:  # 布局缺失
        raise RuntimeError("Robot action layout is not initialized.")  # 报错
    arm_slice = None  # 机械臂切片初始为空
    grip_slice = None  # 夹爪切片初始为空
    for seg in layout.segments:  # 遍历各动作段
        name = ".".join(str(p) for p in seg.name).lower()  # 段名拼接并转小写
        if arm_slice is None and ("manipulator" in name or "arm" in name):  # 首次匹配机械臂段
            arm_slice = slice(seg.start, seg.stop)  # 记录机械臂切片
        if grip_slice is None and "gripper" in name:  # 首次匹配夹爪段
            grip_slice = slice(seg.start, seg.stop)  # 记录夹爪切片
    if arm_slice is None or grip_slice is None:  # 任一切片缺失
        raise ValueError("Expected one manipulator segment and one gripper segment.")  # 报错
    return ActionSlices(int(layout.total_dim), arm_slice, grip_slice)  # 返回动作切片


def _manual_gripper_action(  # 构造手动夹爪动作
    args: argparse.Namespace,  # 命令行参数
    *,  # 以下为仅关键字参数
    slices: ActionSlices,  # 动作切片
    low: torch.Tensor,  # 动作下界
    high: torch.Tensor,  # 动作上界
    device: torch.device,  # 目标设备
) -> torch.Tensor | None:  # 返回手动动作或空
    if args.gripper_mode != "manual":  # 非手动模式
        return None  # 返回空
    if args.manual_gripper_q is None:  # 缺手动关节值
        raise ValueError("--gripper-mode manual requires --manual-gripper-q.")  # 报错
    width = slices.gripper.stop - slices.gripper.start  # 夹爪动作宽度
    action = torch.tensor(  # 构造手动夹爪动作
        args.manual_gripper_q, dtype=torch.float32, device=device  # 手动关节值
    ).reshape(-1)  # 展平
    if action.numel() == 1 and width > 1:  # 单值且需扩展
        action = action.expand(width).clone()  # 扩展到宽度
    if action.numel() != width:  # 长度不符
        raise ValueError(  # 报错
            f"--manual-gripper-q expected {width} values, got {action.numel()}."  # 期望值数量与实际数量
        )  # 结束报错
    return torch.minimum(  # 返回裁剪后的动作
        torch.maximum(action, low[slices.gripper]), high[slices.gripper]  # 夹在上下界之间
    )  # 结束裁剪


def _target_orientation(  # 计算叠加工具角后的目标姿态
    obs: dict, args: argparse.Namespace, device: torch.device  # 观测、参数、设备
) -> torch.Tensor:  # 返回目标四元数
    current = tcp_quat(obs, device)  # 当前 TCP 姿态
    delta = rpy_quat_wxyz(  # 构造工具姿态增量四元数
        math.radians(args.tool_roll_deg),  # 滚转角转弧度
        math.radians(args.tool_pitch_deg),  # 俯仰角转弧度
        math.radians(args.tool_yaw_deg),  # 偏航角转弧度
        device,  # 设备
    )  # 结束工具姿态增量构造
    return quat_normalize_wxyz(quat_mul_wxyz(delta, current))  # 叠加增量后归一化


def _eef_pos(obs: dict, device: torch.device) -> torch.Tensor:  # 读取末端执行器位置
    tensor = torch.as_tensor(  # 转为张量
        obs["state"]["manipulator"]["eef_pos"],  # 末端位置
        dtype=torch.float32,  # float32
        device=device,  # 设备
    )  # 结束末端位置张量转换
    if tensor.ndim == 2:  # 二维批量
        tensor = tensor[0]  # 取首个样本
    return tensor.reshape(-1)[:3].contiguous()  # 取前三维


def _eef_quat(obs: dict, device: torch.device) -> torch.Tensor:  # 读取末端执行器四元数
    tensor = torch.as_tensor(  # 转为张量
        obs["state"]["manipulator"]["eef_quat"],  # 末端四元数
        dtype=torch.float32,  # float32
        device=device,  # 设备
    )  # 结束末端四元数张量转换
    if tensor.ndim == 2:  # 二维批量
        tensor = tensor[0]  # 取首个样本
    return quat_normalize_wxyz(tensor.reshape(-1)[:4].contiguous())  # 取前四维并归一化


def _make_action(  # 构造完整环境动作
    *,  # 以下为仅关键字参数
    obs: dict,  # 观测字典
    target: torch.Tensor,  # 目标位置
    target_quat: torch.Tensor,  # 目标姿态
    control_frame: TcpToWristFrame,  # TCP 转手腕变换
    grip_alpha: float,  # 夹爪开合值
    gripper: GripperProfile,  # 夹爪配置
    slices: ActionSlices,  # 动作切片
    low: torch.Tensor,  # 动作下界
    high: torch.Tensor,  # 动作上界
    arm_mode: str,  # 机械臂模式
    pos_gain: float,  # 位置增益
    max_pos_action: float,  # 最大位置动作
    control_arm: bool,  # 是否控臂
    control_current: torch.Tensor | None = None,  # 可选当前控制点
    tcp_target_for_control_target: Callable[[dict, torch.Tensor], torch.Tensor]  # 控制点转 TCP 函数
    | None = None,  # 可选为空
) -> torch.Tensor:  # 返回动作张量
    action = torch.zeros(slices.total_dim, dtype=torch.float32, device=target.device)  # 初始化动作向量
    arm_dim = slices.arm.stop - slices.arm.start  # 机械臂动作维度
    if control_current is None:  # 未给定控制点位置
        control_current = gripper.control_pos(obs).to(target.device)  # 从观测读取
    if tcp_target_for_control_target is None:  # 未给定目标转换函数
        tcp_target_for_control_target = gripper.tcp_target_for_control_target  # 用夹爪配置的转换
    if arm_dim == 7:  # 七维机械臂（位置 + 四元数）
        control_current = control_current.to(target.device)  # 控制点转目标设备
        if arm_mode in {"closed_loop", "smooth"}:  # 闭环或平滑模式
            pos_error = target - control_current  # 位置误差
            control_target = control_current + torch.clamp(  # 伺服控制点
                pos_gain * pos_error,  # 比例增益后的误差
                -max_pos_action,  # 下限
                max_pos_action,  # 上限
            )  # 结束位置限幅
        else:  # 开环模式
            control_target = target  # 直接用目标
        tcp_target = tcp_target_for_control_target(obs, control_target)  # 控制点目标转 TCP 目标
        wrist_target_pos, wrist_target_quat = control_frame.wrist_target(  # TCP 目标转手腕目标
            tcp_target,  # TCP 目标位置
            target_quat,  # 目标姿态
        )  # 结束 TCP 转手腕目标
        dq = quat_mul_wxyz(  # 手腕姿态相对原点的增量四元数
            wrist_target_quat,  # 手腕目标姿态
            quat_conj_wxyz(control_frame.wrist_origin_quat),  # 手腕原点姿态共轭
        )  # 结束姿态增量计算
        arm = torch.cat(  # 拼接机械臂动作（位置增量 + 姿态增量）
            (  # 动作分量元组
                wrist_target_pos - control_frame.wrist_origin_pos,  # 手腕位置增量
                quat_normalize_wxyz(dq),  # 归一化姿态增量
            ),  # 结束动作分量元组
            dim=0,  # 沿维度拼接
        )  # 结束机械臂动作拼接
    elif arm_dim == 6:  # 六维机械臂（仅位置）
        arm = torch.zeros(6, dtype=torch.float32, device=target.device)  # 初始化零动作
        if control_arm:  # 若控臂
            pos_error = target - control_current.to(target.device)  # 位置误差
            arm[:3] = torch.clamp(pos_gain * pos_error, -max_pos_action, max_pos_action)  # 位置伺服
    else:  # 不支持的维度
        raise ValueError(f"Unsupported arm action width {arm_dim}.")  # 报错

    action[slices.arm] = arm  # 写入机械臂动作
    action[slices.gripper] = gripper.action(grip_alpha)  # 写入夹爪动作
    return torch.minimum(torch.maximum(action, low), high)  # 裁剪到动作空间


def _capture_video_frame(env, camera_name: str | None) -> np.ndarray | None:  # 抓取一帧视频图像
    rendered = env.render("rgb_array")  # 渲染 RGB 帧
    if rendered is None:  # 无渲染结果
        return None  # 返回空
    if isinstance(rendered, dict):  # 字典形式（多相机）
        if not rendered:  # 空字典
            return None  # 返回空
        selected = camera_name if camera_name in rendered else next(iter(rendered))  # 选择相机
        frame = rendered[selected]  # 取该相机帧
        if isinstance(frame, dict):  # 帧本身是字典
            frame = frame.get("rgb")  # 取 rgb 通道
    else:  # 单帧数组
        frame = rendered  # 直接使用
    if frame is None:  # 帧为空
        return None  # 返回空
    if isinstance(frame, torch.Tensor):  # 张量帧
        frame = frame.detach().cpu().numpy()  # 转 NumPy
    frame = np.asarray(frame)  # 确保为 NumPy 数组
    if frame.ndim == 4:  # 含批量维
        frame = frame[0]  # 取首个样本
    if frame.dtype != np.uint8:  # 非 uint8
        frame = np.clip(frame, 0, 255).astype(np.uint8)  # 裁剪并转 uint8
    return np.ascontiguousarray(frame)  # 返回连续数组


def _save_video(path: Path, frames: list[np.ndarray], *, fps: float) -> None:  # 保存视频文件
    if not frames:  # 无帧
        print(f"video skipped path={path} reason=no_frames")  # 打印跳过信息
        return  # 返回
    path.parent.mkdir(parents=True, exist_ok=True)  # 创建输出目录
    import imageio.v2 as imageio  # 导入 imageio

    imageio.mimsave(path, frames, fps=max(float(fps), 1.0))  # 保存视频
    print(  # 打印保存信息
        f"video saved path={path} frames={len(frames)} fps={max(float(fps), 1.0):.2f}"  # 保存路径、帧数与帧率
    )  # 结束保存信息打印


def _smooth_arm_action(  # 对机械臂动作做低通平滑
    action: torch.Tensor,  # 当前动作
    prev_action: torch.Tensor | None,  # 上一动作
    arm_slice: slice,  # 机械臂动作切片
    smoothing: float,  # 平滑系数
) -> torch.Tensor:  # 返回平滑动作
    alpha = float(max(0.0, min(0.95, smoothing)))  # 平滑系数（上限 0.95）
    if alpha <= 0.0 or prev_action is None:  # 无需平滑或首步
        return action  # 原样返回
    action = action.clone()  # 克隆动作
    action[arm_slice] = (  # 对机械臂切片做低通
        alpha * prev_action[arm_slice] + (1.0 - alpha) * action[arm_slice]  # 加权平均
    )  # 结束机械臂切片低通
    return action  # 返回平滑动作


def _task_summary(task: str, obs: dict) -> str:  # 生成任务状态摘要
    if task.lower() != "lift":  # 仅 lift 任务
        return ""  # 返回空
    other = obs.get("state", {}).get("other", {})  # 读取物体状态
    if not {"cube_pos", "target_pos"}.issubset(other):  # 缺少所需物体
        return ""  # 返回空
    cube = object_pos(obs, "cube_pos")  # 立方体位置
    target = object_pos(obs, "target_pos")  # 目标位置
    tcp = tcp_pos(obs)  # TCP 位置
    qpos = _gripper_qpos(obs)  # 夹爪关节位置
    xy = float(torch.linalg.norm(cube[:2] - target[:2]))  # 立方体到目标 XY 距离
    tcp_xy = float(torch.linalg.norm(tcp[:2] - cube[:2]))  # TCP 到立方体 XY 距离
    tcp_z = float(tcp[2] - cube[2])  # TCP 相对立方体 Z 偏差
    q0 = float(qpos[0]) if qpos.numel() > 0 else 0.0  # 夹爪第 0 关节
    q1 = float(qpos[1]) if qpos.numel() > 1 else 0.0  # 夹爪第 1 关节
    return (  # 返回摘要字符串
        f" lift=(cube_z:{float(cube[2]):.3f},cube_xy:{xy:.3f},"  # 立方体高度与 XY 距离
        f"tcp_cube_xy:{tcp_xy:.3f},tcp_cube_z:{tcp_z:+.3f},"  # TCP 相对立方体偏差
        f"grip_q:[{q0:+.3f},{q1:+.3f}])"  # 夹爪两关节值
    )  # 结束摘要字符串构造


def _gripper_qpos(obs: dict) -> torch.Tensor:  # 读取夹爪关节位置
    qpos = torch.as_tensor(obs["state"]["gripper"]["qpos"], dtype=torch.float32)  # 读取夹爪关节位置
    if qpos.ndim == 2:  # 二维批量
        qpos = qpos[0]  # 取首个样本
    return qpos.reshape(-1).contiguous()  # 展平返回
