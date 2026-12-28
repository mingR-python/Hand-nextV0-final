"""Direct automated lift with osc_pose_abs_quat.

The arm receives one absolute TCP target at a time:
1. Send the TCP to the observed cube center.
2. Close the gripper once the observed TCP is close enough.
3. Lift through intermediate TCP waypoints toward the observed lift goal.
"""

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
import csv  # CSV 表格读写
import json  # JSON 读写
import os  # 操作系统接口
import time  # 时间函数
from dataclasses import dataclass  # 数据类装饰器
from pathlib import Path  # 路径操作
from typing import Any  # 任意类型标注

import torch  # PyTorch 张量计算

try:  # 优先以包内路径导入
    from scripts.automated_data_collection.utils.keyboard_gripper import (  # 导入键盘夹爪工具
        KeyboardGripperControl,  # 键盘夹爪控制
        add_keyboard_gripper_args,  # 键盘夹爪参数注册
        wrap_step_target_for_keyboard,  # 键盘夹爪包装
    )  # 导入键盘夹爪工具
    from scripts.automated_data_collection.utils.runner import GripperProfile  # 导入夹爪配置类
    from scripts.automated_data_collection.utils.target_noise import (  # 导入目标扰动工具
        TargetNoiseState,  # 目标扰动状态
        add_target_noise_args,  # 目标扰动参数注册
    )  # 导入目标扰动工具
except ModuleNotFoundError:  # pragma: no cover - direct file execution fallback.  # 直接运行时的兜底导入
    from utils.keyboard_gripper import (  # type: ignore[no-redef]
        KeyboardGripperControl,  # 从本地目录导入键盘夹爪控制
        add_keyboard_gripper_args,  # 从本地目录导入键盘夹爪参数
        wrap_step_target_for_keyboard,  # 从本地目录导入键盘夹爪包装
    )  # 结束本地导入
    from utils.runner import GripperProfile  # type: ignore[no-redef]  # 从本地目录导入夹爪配置类
    from utils.target_noise import (  # type: ignore[no-redef]
        TargetNoiseState,  # 从本地目录导入目标扰动状态
        add_target_noise_args,  # 从本地目录导入目标扰动参数
    )  # 结束本地导入
from dexsuite.utils.orientation_utils import quat_to_rotmat_wxyz_torch  # 四元数转旋转矩阵

UMI_OPEN_ACTION = (1.0, -1.0)  # UMI 夹爪全开动作
UMI_CLOSE_ACTION = (-1.0, 1.0)  # UMI 夹爪闭合动作


@dataclass(frozen=True)  # 冻结数据类
class ActionSlices:  # 扁平动作向量的分段切片
    """Flat action-vector slices for the arm and gripper segments."""  # 中文释义：机械臂与夹爪分段的扁平动作向量切片。

    total_dim: int  # 动作总维度
    arm: slice  # 机械臂动作切片
    gripper: slice  # 夹爪动作切片


@dataclass  # 可变数据类
class GraspTargetState:  # 跟踪受控下降进度
    """Track the controlled descent into a grasp target."""  # 中文释义：跟踪受控下降到抓取目标的过程。

    descent_progress: float = 0.0  # 下降进度 [0,1]


@dataclass(frozen=True)  # 冻结数据类
class TcpToWristFrame:  # 复位时的 TCP 到手腕变换
    """Reset-time transform because osc_pose_abs_quat controls the wrist link."""  # 中文释义：由于控制器作用于手腕连杆，需要复位时的 TCP 到手腕变换。

    wrist_origin_pos: torch.Tensor  # 复位时手腕原点位置
    wrist_origin_quat: torch.Tensor  # 复位时手腕原点四元数
    tcp_from_wrist_pos: torch.Tensor  # TCP 相对手腕的位置偏移

    @classmethod  # 类方法
    def from_obs(cls, obs: dict, device: torch.device) -> TcpToWristFrame:  # 从观测构建变换
        """Build the reset-time TCP-to-wrist offset from observations."""  # 中文释义：从观测构建复位时的 TCP 到手腕偏移。
        wrist_pos = _eef_pos(obs, device)  # 手腕位置
        wrist_quat = _eef_quat(obs, device)  # 手腕四元数
        tcp_pos = _tcp_pos(obs, device)  # TCP 位置
        wrist_rot = quat_to_rotmat_wxyz_torch(wrist_quat)  # 手腕旋转矩阵
        tcp_from_wrist_pos = (  # 计算 TCP 相对手腕位置
            wrist_rot.transpose(-1, -2)  # 旋转矩阵转置
            .matmul(  # 与位置差相乘
                (tcp_pos - wrist_pos).unsqueeze(-1),  # 世界系 TCP 相对手腕向量
            )  # 结束表达式
            .squeeze(-1)  # 去掉最后维度
        )  # 计算局部偏移
        return cls(  # 返回变换实例
            wrist_origin_pos=wrist_pos.detach().clone(),  # 手腕原点位置
            wrist_origin_quat=wrist_quat.detach().clone(),  # 手腕原点四元数
            tcp_from_wrist_pos=tcp_from_wrist_pos.detach().clone(),  # TCP 相对偏移
        )  # 返回变换

    def wrist_pos_for_tcp(self, tcp_target_pos: torch.Tensor) -> torch.Tensor:  # 由 TCP 目标求手腕位置
        """Return the wrist target position that places the TCP at `tcp_target_pos`."""  # 中文释义：返回使 TCP 到达目标位置所需的手腕目标位置。
        wrist_rot = quat_to_rotmat_wxyz_torch(self.wrist_origin_quat)  # 手腕旋转矩阵
        return tcp_target_pos - wrist_rot.matmul(  # 由旋转矩阵反算手腕位置
            self.tcp_from_wrist_pos.unsqueeze(-1),  # TCP 相对偏移向量
        ).squeeze(-1)  # 返回手腕目标位置


class TraceRecorder:  # 记录目标、动作、观测与 Mink 求解输出
    """Capture commanded targets, actions, observations, and Mink solve outputs."""  # 中文释义：记录目标指令、动作、观测与 Mink 求解输出。

    def __init__(self, args: argparse.Namespace, env, slices: ActionSlices) -> None:  # 初始化记录器
        """Create a trace directory and initialize per-step buffers."""  # 中文释义：创建轨迹目录并初始化逐步缓冲。
        stamp = time.strftime("%Y%m%d_%H%M%S")  # 时间戳
        self.root = Path(args.trace_dir).expanduser() / f"{args.trace_prefix}_{stamp}"  # 记录根目录
        self.root.mkdir(parents=True, exist_ok=True)  # 创建目录
        self.args = args  # 保存参数
        self.env = env  # 保存环境
        self.slices = slices  # 保存动作切片
        self.rows: list[dict[str, Any]] = []  # 记录行
        self.last_solver: dict[str, Any] = {}  # 最近求解输出
        self.meta: dict[str, Any] = {  # 初始化元数据
            "script": "lift_automated.py",  # 脚本名
            "task": args.task,  # 任务名
            "control_hz": int(args.control_hz),  # 控制频率
            "grasp_z_offset": float(args.grasp_z_offset),  # 抓取 Z 偏移
            "pregrasp_z_offset": float(args.pregrasp_z_offset),  # 预抓取 Z 偏移
            "descend_start_xy": float(args.descend_start_xy),  # 下降起始 XY
            "descend_end_xy": float(args.descend_end_xy),  # 下降结束 XY
            "descend_progress_step": float(args.descend_progress_step),  # 下降进度步长
            "reach_tolerance": float(args.reach_tolerance),  # 到达容差
            "move_to_cube_steps": int(args.move_to_cube_steps),  # 移向立方体步数
            "close_steps": int(args.close_steps),  # 闭合步数
            "settle_steps": int(args.settle_steps),  # 稳定步数
            "lift_steps": int(args.lift_steps),  # 抬升步数
            "lift_start_progress": float(args.lift_start_progress),  # 抬升起始进度
            "hold_steps": int(args.hold_steps),  # 保持步数
            "contact_force_threshold": float(args.contact_force_threshold),  # 接触力阈值
            "contact_min_alpha": float(args.contact_min_alpha),  # 最小接触夹爪值
            "target_noise_xy_std": float(args.target_noise_xy_std),  # XY 扰动标准差
            "target_noise_z_std": float(args.target_noise_z_std),  # Z 扰动标准差
            "target_noise_hold_steps": int(args.target_noise_hold_steps),  # 扰动保持步数
            "target_noise_max_xy": float(args.target_noise_max_xy),  # XY 扰动上限
            "target_noise_max_z": float(args.target_noise_max_z),  # Z 扰动上限
            "target_noise_phases": args.target_noise_phases,  # 扰动阶段
            "target_noise_seed": args.target_noise_seed,  # 扰动种子
            "gripper_mode": args.gripper_mode,  # 夹爪模式
            "keyboard_gripper_speed": float(args.keyboard_gripper_speed),  # 键盘夹爪速度
            "keyboard_gripper_initial_alpha": float(  # 键盘夹爪初始值字段
                args.keyboard_gripper_initial_alpha  # 读取键盘夹爪初始值
            ),  # 键盘夹爪初始值
            "keyboard_gripper_invert": bool(args.keyboard_gripper_invert),  # 键盘夹爪反转
        }  # 结束元数据
        self._add_controller_meta(env)  # 追加控制器元数据

    def _add_controller_meta(self, env) -> None:  # 记录控制器与求解器信息
        ctrl = getattr(getattr(env, "robot", None), "arm_ctrl", None)  # 机械臂控制器
        backend = getattr(ctrl, "_backend", None)  # Mink 后端
        self.meta["controller"] = {  # 控制器信息字典
            "name": type(ctrl).__name__ if ctrl is not None else None,  # 控制器类名
            "backend": getattr(ctrl, "backend", None),  # 后端名
            "normalized": getattr(ctrl, "normalized", None),  # 是否归一化
            "clip": getattr(ctrl, "clip", None),  # 是否裁剪
            "lin_range": _json_value(getattr(ctrl, "lin_range", None)),  # 线速度范围
            "mink_dt": getattr(ctrl, "mink_dt", None),  # Mink 时间步
            "mink_substeps": getattr(ctrl, "mink_substeps", None),  # Mink 子步数
            "integration_dt": getattr(ctrl, "_integration_dt", None),  # 积分时间步
        }  # 结束控制器信息
        if backend is not None:  # 有后端
            self.meta["mink_backend"] = {  # Mink 后端信息字典
                "solver": getattr(backend, "solver", None),  # 求解器
                "frame_type": getattr(backend, "frame_type", None),  # 坐标系类型
                "position_cost": _json_value(getattr(backend, "position_cost", None)),  # 位置代价
                "orientation_cost": _json_value(  # 姿态代价字段
                    getattr(backend, "orientation_cost", None)  # 读取姿态代价
                ),  # 姿态代价
                "posture_cost": _json_value(getattr(backend, "posture_cost", None)),  # 姿态保持代价
                "damping_cost": _json_value(getattr(backend, "damping_cost", None)),  # 阻尼代价
                "lm_damping": getattr(backend, "lm_damping", None),  # LM 阻尼
                "qp_damping": getattr(backend, "qp_damping", None),  # QP 阻尼
                "max_joint_step": getattr(backend, "max_joint_step", None),  # 最大关节步长
                "configuration_limit_gain": getattr(  # 配置限位增益字段
                    backend, "configuration_limit_gain", None  # 读取配置限位增益
                ),  # 配置限位增益
                "pos_tol": getattr(backend, "pos_tol", None),  # 位置容差
                "rot_tol": getattr(backend, "rot_tol", None),  # 姿态容差
            }  # 结束后端信息

    def install_solver_trace(self, env) -> None:  # 包装求解器以记录输出
        """Wrap the Mink backend solver so each command records solve outputs."""  # 中文释义：包装 Mink 后端求解器，使每条指令都记录求解输出。
        ctrl = getattr(getattr(env, "robot", None), "arm_ctrl", None)  # 机械臂控制器
        backend = getattr(ctrl, "_backend", None)  # 后端
        if backend is None or not hasattr(backend, "solve_targets"):  # 无可用求解器
            self.meta["solver_trace"] = "unavailable"  # 标记不可用
            return  # 返回

        original = backend.solve_targets  # 备份原始求解函数
        recorder = self  # 引用记录器

        def wrapped_solve_targets(**kwargs):  # 包装求解
            q_cmd = original(**kwargs)  # 调用原始求解
            recorder.last_solver = {  # 记录求解输出
                "iterations": int(kwargs.get("iterations", 0)),  # 迭代次数
                "integration_dt": float(kwargs.get("integration_dt", 0.0)),  # 积分时间步
                "q_init": _tensor_values(kwargs.get("q_init")),  # 初始关节
                "pos_tgt": _tensor_values(kwargs.get("pos_tgt")),  # 位置目标
                "quat_tgt": _tensor_values(kwargs.get("quat_tgt")),  # 姿态目标
                "q_cmd": _tensor_values(q_cmd),  # 输出关节
            }  # 记录求解输出
            return q_cmd  # 返回结果

        backend.solve_targets = wrapped_solve_targets  # 替换求解函数
        self.meta["solver_trace"] = "wrapped"  # 标记已包装

    def record(  # 记录一步采样
        self,  # 当前实例
        *,  # 仅关键字参数分隔
        episode: int,  # 回合编号参数
        step_idx: int,  # 步编号参数
        phase: str,  # 阶段名参数
        obs_before: dict,  # 步前观测参数
        obs_after: dict,  # 步后观测参数
        target: torch.Tensor,  # 目标张量参数
        action: torch.Tensor,  # 动作张量参数
        grip_alpha: float,  # 夹爪开合值参数
        reward,  # 奖励
        terminated,  # 终止标志
        truncated,  # 截断标志
        info: dict,  # 附加信息参数
    ) -> None:  # 无返回值
        """Append one sampled environment step to the in-memory trace."""  # 中文释义：把一步采样环境交互追加到内存轨迹。
        if step_idx % max(1, int(self.args.trace_every)) != 0:  # 未到采样间隔
            return  # 直接返回

        device = target.device  # 目标设备
        tcp_before = _tcp_pos(obs_before, device)  # 步前 TCP
        tcp_after = _tcp_pos(obs_after, device)  # 步后 TCP
        control_before = _control_pos(self.env, obs_before, device)  # 步前控制点
        control_after = _control_pos(self.env, obs_after, device)  # 步后控制点
        cube_before = _object_pos(obs_before, "cube_pos", device)  # 步前立方体
        cube_after = _object_pos(obs_after, "cube_pos", device)  # 步后立方体
        goal_after = _goal_pos(obs_after, device)  # 步后目标
        eef_before = _eef_pos(obs_before, device)  # 步前末端
        eef_after = _eef_pos(obs_after, device)  # 步后末端
        arm_action = action[self.slices.arm]  # 机械臂动作
        grip_action = action[self.slices.gripper]  # 夹爪动作

        row: dict[str, Any] = {  # 构造记录行
            "episode": int(episode),  # 回合编号
            "step": int(step_idx),  # 步编号
            "phase": phase,  # 阶段
            "grip_alpha": float(grip_alpha),  # 夹爪值
            "reward": _scalar(reward),  # 奖励
            "terminated": _bool_scalar(terminated),  # 是否终止
            "truncated": _bool_scalar(truncated),  # 是否截断
            "success": _bool_scalar(info.get("success", False)),  # 是否成功
            "target_err_after": float(torch.linalg.norm(control_after - target)),  # 目标误差
            "target_xy_err_after": float(  # XY 目标误差字段
                torch.linalg.norm(control_after[:2] - target[:2])  # 计算 XY 目标误差
            ),  # XY 目标误差
            "target_z_err_after": float(control_after[2] - target[2]),  # Z 目标误差
            "cube_xy_err_after": float(  # 控制点与立方体 XY 误差字段
                torch.linalg.norm(control_after[:2] - cube_after[:2])  # 计算 XY 误差
            ),  # 控制点与立方体 XY 误差
            "cube_z_err_after": float(control_after[2] - cube_after[2]),  # 控制点与立方体 Z 误差
            "contact_after": float(_tactile_contact(obs_after, device)),  # 触觉接触
            "contact_force_after": float(_tactile_force_norm(obs_after, device)),  # 接触力
            "arm_action_norm": float(torch.linalg.norm(arm_action)),  # 机械臂动作范数
            "arm_pos_action_norm": float(torch.linalg.norm(arm_action[:3])),  # 位置动作范数
            "arm_quat_action_norm": float(torch.linalg.norm(arm_action[3:7])),  # 姿态动作范数
            "qpos_step_norm": float(  # 关节单步变化范数字段
                torch.linalg.norm(  # 计算范数
                    _state_vec(obs_after, "manipulator", "qpos", device)  # 步后机械臂关节
                    - _state_vec(obs_before, "manipulator", "qpos", device),  # 减步前关节
                ),  # 结束表达式
            ),  # 关节单步变化范数
        }  # 结束记录行
        _add_vec(row, "target", target)  # 记录目标
        _add_vec(row, "tcp_before", tcp_before)  # 记录步前 TCP
        _add_vec(row, "tcp_after", tcp_after)  # 记录步后 TCP
        _add_vec(row, "control_before", control_before)  # 记录步前控制点
        _add_vec(row, "control_after", control_after)  # 记录步后控制点
        _add_vec(row, "cube_before", cube_before)  # 记录步前立方体
        _add_vec(row, "cube_after", cube_after)  # 记录步后立方体
        _add_vec(row, "goal_after", goal_after)  # 记录步后目标
        _add_vec(row, "eef_before", eef_before)  # 记录步前末端
        _add_vec(row, "eef_after", eef_after)  # 记录步后末端
        _add_vec(row, "arm_action", arm_action)  # 记录机械臂动作
        _add_vec(row, "grip_action", grip_action)  # 记录夹爪动作
        _add_vec(  # 追加向量分量
            row,  # 记录行
            "arm_qpos_before",  # 步前关节字段
            _state_vec(obs_before, "manipulator", "qpos", device),  # 步前关节值
        )  # 记录步前关节
        _add_vec(  # 追加向量分量
            row, "arm_qpos_after", _state_vec(obs_after, "manipulator", "qpos", device)  # 记录步后关节
        )  # 记录步后关节
        _add_vec(  # 追加向量分量
            row, "grip_qpos_after", _state_vec(obs_after, "gripper", "qpos", device)  # 记录步后夹爪关节
        )  # 记录步后夹爪关节

        solver = self.last_solver  # 最近求解输出
        row["solver_iterations"] = solver.get("iterations", "")  # 求解迭代数
        row["solver_integration_dt"] = solver.get("integration_dt", "")  # 求解时间步
        _add_list(row, "solver_pos_tgt", solver.get("pos_tgt", []))  # 求解位置目标
        _add_list(row, "solver_quat_tgt", solver.get("quat_tgt", []))  # 求解姿态目标
        _add_list(row, "solver_q_init", solver.get("q_init", []))  # 求解初始关节
        _add_list(row, "solver_q_cmd", solver.get("q_cmd", []))  # 求解输出关节
        if solver.get("q_init") and solver.get("q_cmd"):  # 两者均存在
            q_init = torch.tensor(solver["q_init"], dtype=torch.float32)  # 初始关节张量
            q_cmd = torch.tensor(solver["q_cmd"], dtype=torch.float32)  # 输出关节张量
            n = min(q_init.numel(), q_cmd.numel())  # 取较小长度
            q_step = q_cmd[:n] - q_init[:n]  # 关节变化
            row["solver_q_step_norm"] = float(torch.linalg.norm(q_step))  # 关节变化范数
            row["solver_q_step_absmax"] = float(q_step.abs().max())  # 关节变化最大绝对值

        self.rows.append(row)  # 追加记录

    def save(self) -> list[Path]:  # 保存轨迹文件
        """Write the trace CSV, metadata JSON, and optional summary plot."""  # 中文释义：写出轨迹 CSV、元数据 JSON 与可选的摘要图。
        csv_path = self.root / "trajectory.csv"  # CSV 路径
        meta_path = self.root / "metadata.json"  # 元数据路径
        plot_path = self.root / "trajectory_summary.png"  # 绘图路径

        keys = _csv_keys(self.rows)  # 列名
        with csv_path.open("w", newline="") as f:  # 打开 CSV
            writer = csv.DictWriter(f, fieldnames=keys)  # 字典写入器
            writer.writeheader()  # 写表头
            writer.writerows(self.rows)  # 写数据
        with meta_path.open("w") as f:  # 打开元数据文件
            json.dump(self.meta, f, indent=2, sort_keys=True)  # 写出 JSON

        paths = [csv_path, meta_path]  # 已保存路径
        if self._save_plot(plot_path):  # 尝试绘图
            paths.append(plot_path)  # 追加绘图路径
        return paths  # 返回路径列表

    def _save_plot(self, path: Path) -> bool:  # 绘制轨迹摘要图
        if not self.rows:  # 无记录
            return False  # 返回失败
        try:  # 尝试导入绘图库
            import matplotlib  # 导入 matplotlib

            matplotlib.use("Agg")  # 使用无界面后端
            import matplotlib.pyplot as plt  # 导入绘图接口
        except (ImportError, OSError, RuntimeError):  # 导入失败
            return False  # 返回失败

        steps = [row["step"] for row in self.rows]  # 步序列
        phases = [row["phase"] for row in self.rows]  # 阶段序列
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)  # 创建四子图
        axes[0].plot(  # 绘制第一子图
            steps, [row["target_err_after"] for row in self.rows], label="target err"  # 目标误差曲线
        )  # 绘制目标误差
        axes[0].plot(  # 绘制第一子图
            steps,  # 总步数
            [row["target_xy_err_after"] for row in self.rows],  # XY 目标误差序列
            label="target xy err",  # XY 目标误差图例
        )  # 绘制 XY 目标误差
        axes[0].legend(loc="best")  # 图例
        axes[0].set_ylabel("meters")  # Y 轴标签

        axes[1].plot(steps, [row["target_2"] for row in self.rows], label="target z")  # 目标 Z
        axes[1].plot(steps, [row["tcp_after_2"] for row in self.rows], label="tcp z")  # TCP Z
        axes[1].plot(steps, [row["cube_after_2"] for row in self.rows], label="cube z")  # 立方体 Z
        axes[1].legend(loc="best")  # 图例
        axes[1].set_ylabel("z")  # Y 轴标签

        axes[2].plot(  # 绘制第三子图
            steps,  # 总步数
            [row["arm_pos_action_norm"] for row in self.rows],  # 位置动作范数序列
            label="arm pos action norm",  # 位置动作图例
        )  # 绘制位置动作范数
        axes[2].plot(  # 绘制第三子图
            steps,  # 总步数
            [row.get("solver_q_step_absmax", 0.0) for row in self.rows],  # 关节步长最大序列
            label="solver q step max",  # 关节步长图例
        )  # 绘制关节变化最大值
        axes[2].legend(loc="best")  # 图例
        axes[2].set_ylabel("action/q")  # Y 轴标签

        axes[3].plot(  # 绘制第四子图
            steps, [row["grip_alpha"] for row in self.rows], label="grip alpha"  # 夹爪值曲线
        )  # 绘制夹爪值
        axes[3].plot(  # 绘制第四子图
            steps, [row["cube_xy_err_after"] for row in self.rows], label="tcp-cube xy"  # 续行说明
        )  # 绘制 TCP 与立方体 XY 误差
        axes[3].plot(  # 绘制第四子图
            steps, [row["contact_after"] for row in self.rows], label="contact"  # 续行说明
        )  # 绘制接触信号
        axes[3].legend(loc="best")  # 图例
        axes[3].set_ylabel("grip / meters")  # Y 轴标签
        axes[3].set_xlabel("step")  # X 轴标签

        last_phase = None  # 上一阶段
        for step, phase in zip(steps, phases, strict=False):  # 遍历阶段变化点
            if phase != last_phase:  # 阶段变化
                for ax in axes:  # 每个子图
                    ax.axvline(step, color="0.8", linewidth=0.8)  # 绘制分隔线
                axes[0].text(  # 开始调用或表达式
                    step,  # 参数：step
                    axes[0].get_ylim()[1],  # 续行说明
                    phase,  # 参数：phase
                    rotation=90,  # 续行说明
                    va="top",  # 续行说明
                    fontsize=8,  # 续行说明
                )  # 标注阶段名
                last_phase = phase  # 更新上一阶段

        fig.tight_layout()  # 紧凑布局
        fig.savefig(path, dpi=160)  # 保存图片
        plt.close(fig)  # 关闭图形
        return True  # 返回成功


def parse_args() -> argparse.Namespace:  # 解析命令行参数
    """Parse command-line arguments for the lift collector."""  # 中文释义：解析抬升采集器的命令行参数。
    parser = argparse.ArgumentParser(description=__doc__)  # 以模块文档作为说明
    parser.add_argument("--task", default="lift")  # 任务名
    parser.add_argument("--manipulator", default="franka")  # 机械臂
    parser.add_argument("--gripper", default="umi")  # 夹爪
    parser.add_argument("--episodes", type=int, default=10)  # 回合数
    parser.add_argument("--max-attempts", type=int, default=None)  # 最大尝试次数
    parser.add_argument("--max-steps", type=int, default=700)  # 最大步数
    parser.add_argument("--control-hz", type=int, default=20)  # 控制频率
    parser.add_argument("--viewer", action="store_true")  # 是否弹窗
    parser.add_argument(  # 开始调用或表达式
        "--render-mode", choices=("human", "rgb_array", "none"), default="none"  # 格式化文本片段
    )  # 渲染模式
    parser.add_argument("--cameras", default="front,wrist,right_side")  # 相机列表
    parser.add_argument("--modalities", default="rgb")  # 模态
    parser.add_argument("--dataset-root", type=Path, default=None)  # 数据集根目录
    parser.add_argument("--save-all", action="store_true")  # 保存所有回合
    parser.add_argument("--no-record", action="store_true")  # 禁用记录
    parser.add_argument("--print-every", type=int, default=25)  # 打印间隔
    parser.add_argument("--grasp-z-offset", type=float, default=0.0165)  # 抓取 Z 偏移
    parser.add_argument("--pregrasp-z-offset", type=float, default=0.100)  # 预抓取 Z 偏移
    parser.add_argument("--descend-start-xy", type=float, default=0.015)  # 下降起始 XY
    parser.add_argument("--descend-end-xy", type=float, default=0.006)  # 下降结束 XY
    parser.add_argument("--descend-progress-step", type=float, default=0.025)  # 下降进度步长
    parser.add_argument("--reach-tolerance", type=float, default=0.025)  # 到达容差
    parser.add_argument("--move-to-cube-steps", type=int, default=100)  # 移向立方体步数
    parser.add_argument("--close-steps", type=int, default=5)  # 闭合步数
    parser.add_argument("--settle-steps", type=int, default=2)  # 稳定步数
    parser.add_argument("--lift-steps", type=int, default=50)  # 抬升步数
    parser.add_argument("--lift-start-progress", type=float, default=0.0)  # 抬升起始进度
    parser.add_argument("--hold-steps", type=int, default=10)  # 保持步数
    parser.add_argument("--contact-force-threshold", type=float, default=1e-5)  # 接触力阈值
    parser.add_argument("--contact-min-alpha", type=float, default=1.0)  # 最小接触夹爪值
    add_target_noise_args(parser)  # 注册目标扰动参数
    add_keyboard_gripper_args(parser)  # 注册键盘夹爪参数
    parser.add_argument("--trace-dir", type=Path, default=None)  # 轨迹记录目录
    parser.add_argument("--trace-prefix", default="lift_trace")  # 轨迹记录前缀
    parser.add_argument("--trace-every", type=int, default=1)  # 轨迹采样间隔
    return parser.parse_args()  # 返回解析结果


def main() -> int:  # noqa: PLR0915  # 运行直接自动化抬升采集
    """Run direct automated lift collection."""  # 中文释义：运行直接自动化抬升采集。
    args = parse_args()  # 解析参数
    if args.viewer:  # 需要弹窗
        args.render_mode = "human"  # 渲染模式设为 human
    os.environ.setdefault(  # 开始调用或表达式
        "PYOPENGL_PLATFORM", "glx" if args.render_mode == "human" else "egl"  # 格式化文本片段
    )  # 设置 OpenGL 平台

    env = _make_env(args)  # 创建环境
    logger = None  # 记录器初始为空
    trace = None  # 轨迹记录器初始为空
    gripper_control = KeyboardGripperControl.from_args(args)  # 创建键盘夹爪控制
    original_step_target = _step_target  # 备份原始单步目标函数
    try:  # 主运行流程
        gripper_control.start()  # 启动键盘监听
        globals()["_step_target"] = wrap_step_target_for_keyboard(  # 用键盘控制包装单步函数
            original_step_target,  # 原始函数
            gripper_control,  # 键盘控制对象
        )  # 完成包装
        obs, _ = env.reset()  # 重置环境
        if env.horizon is not None and int(args.max_steps) > int(env.horizon):  # 步数超环境上限
            env.horizon = int(args.max_steps)  # 放宽上限

        if not args.no_record:  # 需要记录
            from dexsuite.utils.lerobot_logger import LeRobotLogger  # 导入记录器

            logger = LeRobotLogger(task=args.task, env=env, root_dir=args.dataset_root)  # 创建记录器

        slices = _action_slices(env)  # 获取动作切片
        low = torch.as_tensor(  # 开始调用或表达式
            env.action_space.low, dtype=torch.float32, device=env.device  # 续行说明
        )  # 动作下界
        high = torch.as_tensor(  # 开始调用或表达式
            env.action_space.high, dtype=torch.float32, device=env.device  # 续行说明
        )  # 动作上界
        if args.trace_dir is not None:  # 需要记录轨迹
            trace = TraceRecorder(args, env, slices)  # 创建轨迹记录器
            trace.install_solver_trace(env)  # 包装求解器

        successes = 0  # 成功计数
        dropped = 0  # 丢弃计数
        attempts = 0  # 尝试计数
        saved = 0  # 保存计数
        max_attempts = args.max_attempts or max(args.episodes, args.episodes * 5)  # 最大尝试次数

        while successes < args.episodes and attempts < max_attempts:  # 主回合循环
            if attempts > 0:  # 非首个回合
                obs, _ = env.reset()  # 重置环境
            episode = attempts  # 回合编号
            attempts += 1  # 尝试计数加一

            frame = TcpToWristFrame.from_obs(obs, env.device)  # 坐标系变换
            print(  # 打印信息
                f"episode={episode} tcp={_fmt(_tcp_pos(obs, env.device))} "  # 格式化文本片段
                f"cube={_fmt(_cube_target(obs, args, env.device))} "  # 格式化文本片段
                f"goal={_fmt(_goal_pos(obs, env.device))}",  # 格式化文本片段
            )  # 打印回合信息

            success, obs, saved_now = _run_episode(  # 运行一个回合
                env,  # 环境对象
                obs,  # 观测字典
                args,  # 命令行参数
                frame,  # 坐标系变换
                slices,  # 动作切片
                low,  # 动作下界
                high,  # 动作上界
                logger,  # 记录器
                episode,  # 回合编号
                trace,  # 轨迹记录器
            )  # 执行回合
            saved += saved_now  # 累计保存数
            if success:  # 若成功
                successes += 1  # 成功计数加一
                print(f"episode={episode} success")  # 打印成功
            else:  # 否则
                dropped += 1  # 丢弃计数加一
                print(f"episode={episode} dropped")  # 打印丢弃

        print(  # 打印信息
            f"done successes={successes} dropped={dropped} attempts={attempts}"  # 格式化文本片段
            + (f" saved={saved}" if logger is not None else " no_record=True"),  # 续行说明
        )  # 打印完成统计
        if trace is not None:  # 有轨迹记录器
            paths = trace.save()  # 保存轨迹
            print("trace saved " + " ".join(str(path) for path in paths))  # 打印保存路径
        return 0  # 返回成功
    finally:  # 无论成功失败都要清理
        if logger is not None:  # 记录器存在
            logger.close()  # 关闭记录器
        globals()["_step_target"] = original_step_target  # 恢复原始单步函数
        gripper_control.close()  # 关闭键盘监听
        env.close()  # 关闭环境


def _run_episode(  # noqa: C901, PLR0911, PLR0912  # 执行单个抬升回合
    env,  # 环境对象
    obs: dict,  # 观测字典参数
    args: argparse.Namespace,  # 命令行参数
    frame: TcpToWristFrame,  # 坐标系变换参数
    slices: ActionSlices,  # 动作切片参数
    low: torch.Tensor,  # 动作下界张量
    high: torch.Tensor,  # 动作上界张量
    logger,  # 记录器
    episode: int,  # 回合编号参数
    trace: TraceRecorder | None,  # 轨迹记录器参数
) -> tuple[bool, dict, int]:  # 返回成功标志、观测与保存数
    step_idx = 0  # 步编号初始化
    cube_target = _cube_target(obs, args, env.device)  # 立方体抓取目标
    goal_target = _goal_pos(obs, env.device)  # 抬升目标
    grasp_state = GraspTargetState()  # 抓取目标状态
    target_noise = TargetNoiseState.from_args(args, episode=episode)  # 目标扰动

    reached = False  # 是否到达抓取点
    for _ in range(int(args.move_to_cube_steps)):  # 移向立方体阶段
        target = _dynamic_grasp_target(  # 动态抓取目标
            obs,  # 观测字典
            args,  # 命令行参数
            cube_target,  # 立方体目标
            env.device,  # 环境设备
            grasp_state,  # 抓取状态
            control_pos=_control_pos(env, obs, env.device),  # 控制点位置
        )  # 计算目标
        target = target_noise.apply(target, "to_cube")  # 施加目标扰动
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            target,  # 目标位置
            grip_alpha=0.0,  # 夹爪全开
            trace=trace,  # 轨迹记录
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase="to_cube",  # 阶段
        )  # 执行一步
        _log_step(env, args, episode, step_idx, "to_cube", obs, target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success:  # 若成功
            return (  # 返回元组
                _finish_episode(logger, args, success=True),  # 成功时收尾
                obs,  # 观测字典
                int(logger is not None),  # 有记录器时计为保存
            )  # 结束并保存
        if _target_error(env, obs, cube_target, env.device) <= float(  # 开始调用或表达式
            args.reach_tolerance  # 续行说明
        ):  # 到达抓取点
            reached = True  # 标记到达
            break  # 退出循环
        if step_idx >= int(args.max_steps):  # 超出步数
            return _finish_episode(logger, args, success=False), obs, 0  # 结束失败

    if not reached:  # 未到达抓取点
        return _finish_episode(logger, args, success=False), obs, 0  # 结束失败

    for i in range(int(args.close_steps)):  # 闭合夹爪阶段
        alpha = _smoothstep(i / max(float(args.close_steps - 1), 1.0))  # 闭合进度
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            cube_target,  # 保持抓取目标
            grip_alpha=alpha,  # 逐步闭合
            trace=trace,  # 轨迹记录
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase="close",  # 阶段
        )  # 执行一步
        _log_step(env, args, episode, step_idx, "close", obs, cube_target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success:  # 若成功
            return (  # 返回元组
                _finish_episode(logger, args, success=True),  # 成功时收尾
                obs,  # 观测字典
                int(logger is not None),  # 有记录器时计为保存
            )  # 结束并保存
        if step_idx >= int(args.max_steps):  # 超出步数
            return _finish_episode(logger, args, success=False), obs, 0  # 结束失败

    for _ in range(int(args.settle_steps)):  # 稳定阶段
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            cube_target,  # 保持抓取目标
            grip_alpha=1.0,  # 夹爪保持闭合
            trace=trace,  # 轨迹记录
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase="settle",  # 阶段
        )  # 执行一步
        _log_step(env, args, episode, step_idx, "settle", obs, cube_target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success:  # 若成功
            return (  # 返回元组
                _finish_episode(logger, args, success=True),  # 成功时收尾
                obs,  # 观测字典
                int(logger is not None),  # 有记录器时计为保存
            )  # 结束并保存
        if step_idx >= int(args.max_steps):  # 超出步数
            return _finish_episode(logger, args, success=False), obs, 0  # 结束失败

    lift_steps = max(int(args.lift_steps), 2)  # 抬升步数（至少 2）
    for i in range(lift_steps):  # 抬升阶段
        target = _smooth_lift_target(  # 计算平滑抬升目标
            cube_target,  # 立方体目标
            goal_target,  # 参数：goal_target
            i,  # 步序
            lift_steps,  # 参数：lift_steps
            start_progress=float(args.lift_start_progress),  # 起始进度
        )  # 得到目标
        target = target_noise.apply(target, "lift", final=i >= lift_steps - 1)  # 施加扰动
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            target,  # 目标位置
            grip_alpha=1.0,  # 夹爪保持闭合
            trace=trace,  # 轨迹记录
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase="lift",  # 阶段
        )  # 执行一步
        _log_step(env, args, episode, step_idx, "lift", obs, target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success:  # 若成功
            return (  # 返回元组
                _finish_episode(logger, args, success=True),  # 成功时收尾
                obs,  # 观测字典
                int(logger is not None),  # 有记录器时计为保存
            )  # 结束并保存
        if step_idx >= int(args.max_steps):  # 超出步数
            return _finish_episode(logger, args, success=False), obs, 0  # 结束失败

    for _ in range(int(args.hold_steps)):  # 保持阶段
        obs, success = _step_target(  # 执行单步
            env,  # 环境对象
            obs,  # 观测字典
            slices,  # 动作切片
            low,  # 动作下界
            high,  # 动作上界
            logger,  # 记录器
            frame,  # 坐标系变换
            goal_target,  # 保持目标点
            grip_alpha=1.0,  # 夹爪保持闭合
            trace=trace,  # 轨迹记录
            episode=episode,  # 回合
            step_idx=step_idx,  # 步编号
            phase="hold",  # 阶段
        )  # 执行一步
        _log_step(env, args, episode, step_idx, "hold", obs, goal_target, success)  # 打印步信息
        step_idx += 1  # 步编号加一
        if success or step_idx >= int(args.max_steps):  # 成功或超步数
            break  # 结束保持

    return (  # 返回元组
        _finish_episode(logger, args, success=success),  # 续行说明
        obs,  # 观测字典
        int(success and logger is not None),  # 续行说明
    )  # 结束回合


def _step_target(  # 执行单步目标
    env,  # 环境对象
    obs: dict,  # 观测字典参数
    slices: ActionSlices,  # 动作切片参数
    low: torch.Tensor,  # 动作下界张量
    high: torch.Tensor,  # 动作上界张量
    logger,  # 记录器
    frame: TcpToWristFrame,  # 坐标系变换参数
    tcp_target: torch.Tensor,  # TCP 目标参数
    *,  # 仅关键字参数分隔
    grip_alpha: float,  # 夹爪开合值参数
    trace: TraceRecorder | None,  # 轨迹记录器参数
    episode: int,  # 回合编号参数
    step_idx: int,  # 步编号参数
    phase: str,  # 阶段名参数
    gripper_control: KeyboardGripperControl | None = None,  # 参数：gripper_control
) -> tuple[dict, bool]:  # 返回新观测与成功标志
    obs_before = obs  # 保存步前观测
    effective_grip_alpha = (  # 开始调用或表达式
        grip_alpha  # 续行说明
        if gripper_control is None  # 续行说明
        else gripper_control.alpha_for_step(grip_alpha)  # 续行说明
    )  # 计算有效夹爪值
    profile = _cached_gripper_profile(env)  # 获取夹爪配置
    tcp_target_for_wrist = profile.tcp_target_for_control_target(obs, tcp_target)  # 控制目标转 TCP 目标
    action = torch.zeros(slices.total_dim, dtype=torch.float32, device=env.device)  # 初始化动作
    action[slices.arm] = _arm_action_for_tcp(frame, tcp_target_for_wrist)  # 写入机械臂动作
    action[slices.gripper] = profile.action(effective_grip_alpha)  # 写入夹爪动作
    action = torch.minimum(torch.maximum(action, low), high)  # 裁剪到动作空间
    next_obs, reward, terminated, truncated, info = env.step(action)  # 执行一步
    if logger is not None:  # 记录器存在
        logger.add_step_pre(  # 开始调用或表达式
            obs,  # 观测字典
            action,  # 参数：action
            reward,  # 奖励
            terminated,  # 终止标志
            truncated,  # 截断标志
            info,  # 参数：info
        )  # 记录一步
    success = bool(torch.as_tensor(info.get("success", False)).reshape(-1)[0])  # 提取成功标志
    if trace is not None:  # 有轨迹记录器
        trace.record(  # 开始调用或表达式
            episode=episode,  # 回合编号
            step_idx=step_idx,  # 步编号
            phase=phase,  # 阶段名
            obs_before=obs_before,  # 续行说明
            obs_after=next_obs,  # 续行说明
            target=tcp_target,  # 记录目标
            action=action,  # 记录动作
            grip_alpha=effective_grip_alpha,  # 续行说明
            reward=reward,  # 续行说明
            terminated=terminated,  # 续行说明
            truncated=truncated,  # 续行说明
            info=info,  # 续行说明
        )  # 记录轨迹
    return next_obs, success  # 返回新观测与成功标志


def _arm_action_for_tcp(  # 由 TCP 目标构造机械臂动作
    frame: TcpToWristFrame,  # 坐标系变换参数
    tcp_target: torch.Tensor,  # TCP 目标参数
) -> torch.Tensor:  # 返回动作向量
    wrist_pos = frame.wrist_pos_for_tcp(tcp_target)  # 手腕目标位置
    dq = torch.tensor(  # 开始调用或表达式
        (1.0, 0.0, 0.0, 0.0), dtype=torch.float32, device=tcp_target.device  # 续行说明
    )  # 单位四元数
    return torch.cat((wrist_pos - frame.wrist_origin_pos, _quat_normalize(dq)), dim=0)  # 返回位置增量与姿态


def _make_env(args: argparse.Namespace):  # 创建 DexSuite 环境
    import dexsuite as ds  # 导入 DexSuite

    cameras = (  # 开始调用或表达式
        None  # 续行说明
        if args.cameras.strip().lower() in {"none", "off", "false"}  # 续行说明
        else [part.strip() for part in args.cameras.split(",") if part.strip()]  # 续行说明
    )  # 解析相机列表
    modalities_arg = getattr(args, "modalities", "rgb")  # 读取模态参数
    modalities = tuple(  # 开始调用或表达式
        part.strip() for part in modalities_arg.split(",") if part.strip()  # 续行说明
    )  # 解析模态元组
    render_mode = None if args.render_mode == "none" else args.render_mode  # 归一化渲染模式
    return ds.make(  # 返回表达式
        args.task,  # 续行说明
        robot=ds.options.RobotOptions(  # 开始调用或表达式
            type_of_robot="single",  # 单臂类型
            visualize_tcp=False,  # 不可视化 TCP
            single=ds.options.ArmOptions(  # 开始调用或表达式
                manipulator=args.manipulator,  # 机械臂
                gripper=args.gripper,  # 夹爪
                manipulator_controller=ds.options.ControllerOptions(  # 开始调用或表达式
                    name="osc_pose_abs_quat",  # 控制器名
                    config={  # 续行说明
                        "normalized": False,  # 不归一化
                        "clip": False,  # 不裁剪
                        "lin_range": [1.5, 1.0, 1.0],  # 线速度范围
                        "mink_substeps": 12,  # Mink 子步数
                        "position_cost": 8.0,  # 位置代价
                        "orientation_cost": 6.0,  # 姿态代价
                        "posture_cost": 0.02,  # 姿态保持代价
                        "damping_cost": 0.004,  # 阻尼代价
                        "max_joint_step": 0.05,  # 最大关节步长
                        "pos_tol": 0.001,  # 位置容差
                        "rot_tol": 0.001,  # 姿态容差
                    },  # 续行说明
                ),  # 结束表达式
                gripper_controller=ds.options.ControllerOptions(  # 开始调用或表达式
                    name="joint_position",  # 夹爪关节位置控制器
                    config={"normalized": True, "clip": False},  # 归一化、不裁剪
                ),  # 结束表达式
            ),  # 结束表达式
        ),  # 结束表达式
        sim=ds.options.SimOptions(control_hz=int(args.control_hz), n_envs=1),  # 仿真选项
        render_mode=render_mode,  # 渲染模式
        cameras=cameras,  # 相机列表
        modalities=modalities,  # 模态
    )  # 返回环境


def _finish_episode(logger, args: argparse.Namespace, success: bool) -> bool:  # 回合收尾
    if logger is None:  # 无记录器
        return success  # 直接返回成功标志
    if success or args.save_all:  # 成功或保存全部
        logger.save_episode()  # 保存回合
    else:  # 否则
        logger.clear_buffer()  # 清空缓冲
    return success  # 返回成功标志


def _log_step(  # 按间隔打印步信息
    env,  # 环境对象
    args: argparse.Namespace,  # 命令行参数
    episode: int,  # 回合编号参数
    step_idx: int,  # 步编号参数
    phase: str,  # 阶段名参数
    obs: dict,  # 观测字典参数
    target: torch.Tensor,  # 目标张量参数
    success: bool,  # 成功标志参数
) -> None:  # 无返回值
    if step_idx % max(1, int(args.print_every)) != 0:  # 未到打印间隔
        return  # 直接返回
    tcp = _tcp_pos(obs, target.device)  # 读取 TCP 位置
    control = _control_pos(env, obs, target.device)  # 读取控制点位置
    cube = _cube_target(obs, args, target.device)  # 读取立方体目标
    print(  # 打印信息
        f"episode={episode} step={step_idx} phase={phase} "  # 格式化文本片段
        f"control_err={float(torch.linalg.norm(control - target)):.4f} "  # 格式化文本片段
        f"tcp_err={float(torch.linalg.norm(tcp - target)):.4f} "  # 格式化文本片段
        f"control_cube={_fmt(control - cube)} tcp_cube={_fmt(tcp - cube)} "  # 格式化文本片段
        f"cube={_fmt(cube)} success={success}",  # 格式化文本片段
    )  # 打印步信息


def _target_error(  # 计算控制点或 TCP 到目标误差
    env_or_obs,  # 参数：env_or_obs
    obs_or_target: dict | torch.Tensor,  # 参数：obs_or_target
    target_or_device: torch.Tensor | torch.device,  # 参数：target_or_device
    device: torch.device | None = None,  # 参数：device
) -> float:  # 返回误差
    if device is None:  # 兼容两种调用形式
        obs = env_or_obs  # 第一参数为观测
        target = obs_or_target  # 第二参数为目标
        target_device = target_or_device  # 第三参数为设备
        return float(torch.linalg.norm(_tcp_pos(obs, target_device) - target))  # 返回 TCP 误差
    return float(  # 返回表达式
        torch.linalg.norm(  # 计算范数
            _control_pos(env_or_obs, obs_or_target, device) - target_or_device  # 续行说明
        )  # 结束表达式
    )  # 返回控制点误差


def _control_pos(env, obs: dict, device: torch.device) -> torch.Tensor:  # 读取控制点位置
    profile = _cached_gripper_profile(env)  # 获取夹爪配置
    return profile.control_pos(obs).to(dtype=torch.float32, device=device)  # 返回控制点位置


def _cached_gripper_profile(env) -> GripperProfile:  # 获取（并缓存）夹爪配置
    profile = getattr(env, "_dexsuite_collection_gripper_profile", None)  # 读取缓存
    if profile is not None:  # 已有缓存
        return profile  # 直接返回
    gripper = getattr(getattr(env, "robot", None), "gripper", None)  # 读取夹爪对象
    gripper_name = str(  # 开始调用或表达式
        getattr(  # 开始调用或表达式
            gripper,  # 参数：gripper
            "_registry_name",  # 格式化文本片段
            getattr(gripper.__class__, "_registry_name", type(gripper).__name__),  # 续行说明
        ),  # 结束表达式
    )  # 推断夹爪名称
    profile = GripperProfile(env=env, gripper_name=gripper_name, task_name="")  # 创建夹爪配置
    env._dexsuite_collection_gripper_profile = profile  # 写入缓存
    return profile  # 返回配置


def _json_value(value) -> Any:  # 转为可 JSON 序列化的值
    if value is None:  # 空值
        return None  # 返回空
    if isinstance(value, torch.Tensor):  # 张量
        return _tensor_values(value)  # 转为数值列表
    if hasattr(value, "tolist"):  # 有 tolist 方法
        return value.tolist()  # 调用 tolist
    if isinstance(value, (int, float, str, bool)):  # 基本类型
        return value  # 原样返回
    return str(value)  # 其他转为字符串


def _tensor_values(value) -> list[float]:  # 提取张量数值
    if value is None:  # 空值
        return []  # 返回空列表
    tensor = torch.as_tensor(value, dtype=torch.float32)  # 转为张量
    if tensor.ndim == 2:  # 二维批量
        tensor = tensor[0]  # 取首个样本
    return [float(v) for v in tensor.reshape(-1)]  # 返回数值列表


def _scalar(value) -> float:  # 提取标量
    tensor = torch.as_tensor(value, dtype=torch.float32)  # 转为张量
    return float(tensor.reshape(-1)[0])  # 返回首个元素


def _bool_scalar(value) -> bool:  # 提取布尔标量
    tensor = torch.as_tensor(value, dtype=torch.bool)  # 转为布尔张量
    return bool(tensor.reshape(-1)[0])  # 返回首个元素


def _add_vec(row: dict[str, Any], prefix: str, value: torch.Tensor) -> None:  # 记录向量分量
    for idx, item in enumerate(_tensor_values(value)):  # 遍历分量
        row[f"{prefix}_{idx}"] = item  # 写入带前缀字段


def _add_list(row: dict[str, Any], prefix: str, value: list[float]) -> None:  # 记录列表分量
    for idx, item in enumerate(value):  # 遍历列表
        row[f"{prefix}_{idx}"] = float(item)  # 写入浮点字段


def _csv_keys(rows: list[dict[str, Any]]) -> list[str]:  # 生成 CSV 列名
    preferred = [  # 首选列顺序
        "episode",  # 回合
        "step",  # 步
        "phase",  # 阶段
        "success",  # 成功
        "reward",  # 奖励
        "target_err_after",  # 目标误差
        "target_xy_err_after",  # XY 目标误差
        "target_z_err_after",  # Z 目标误差
        "cube_xy_err_after",  # 立方体 XY 误差
        "cube_z_err_after",  # 立方体 Z 误差
        "contact_after",  # 接触
        "contact_force_after",  # 接触力
        "grip_alpha",  # 夹爪值
        "arm_action_norm",  # 机械臂动作范数
        "arm_pos_action_norm",  # 位置动作范数
        "solver_q_step_norm",  # 关节步长范数
        "solver_q_step_absmax",  # 关节步长最大值
    ]  # 首选列顺序
    keys = set()  # 所有字段集合
    for row in rows:  # 遍历记录
        keys.update(row)  # 合并字段
    return [key for key in preferred if key in keys] + sorted(  # 返回表达式
        keys.difference(preferred)  # 续行说明
    )  # 首选在前其余排序


def _dynamic_grasp_target(  # 计算随 XY 误差下降的动态抓取目标
    obs: dict,  # 观测字典参数
    args: argparse.Namespace,  # 命令行参数
    grasp_target: torch.Tensor,  # 参数：grasp_target
    device: torch.device,  # 计算设备参数
    state: GraspTargetState,  # 参数：state
    *,  # 仅关键字参数分隔
    control_pos: torch.Tensor | None = None,  # 参数：control_pos
) -> torch.Tensor:  # 返回目标
    tcp = _tcp_pos(obs, device) if control_pos is None else control_pos  # 当前控制点
    xy_err = torch.linalg.norm(tcp[:2] - grasp_target[:2])  # XY 误差
    start_xy = max(float(args.descend_start_xy), float(args.descend_end_xy) + 1e-6)  # 下降起始 XY
    end_xy = max(float(args.descend_end_xy), 0.0)  # 下降结束 XY
    u = torch.clamp((xy_err - end_xy) / (start_xy - end_xy), 0.0, 1.0)  # 归一化误差
    desired_progress = float(1.0 - _smootherstep_tensor(u))  # 期望下降进度
    max_step = max(float(args.descend_progress_step), 1e-6)  # 最大进度增量
    if desired_progress > state.descent_progress:  # 需要继续下降
        state.descent_progress += min(  # 开始调用或表达式
            desired_progress - state.descent_progress, max_step  # 续行说明
        )  # 限幅更新进度
    state.descent_progress = float(max(0.0, min(1.0, state.descent_progress)))  # 钳制进度

    target = grasp_target.detach().clone()  # 复制抓取目标
    target[2] += float(args.pregrasp_z_offset) * (1.0 - state.descent_progress)  # 按进度降低 Z
    return target  # 返回目标


def _smooth_lift_target(  # 计算平滑抬升目标
    start: torch.Tensor,  # 起点参数
    goal: torch.Tensor,  # 终点参数
    step: int,  # 步序参数
    steps: int,  # 总步数参数
    *,  # 仅关键字参数分隔
    start_progress: float,  # 起始进度参数
) -> torch.Tensor:  # 返回目标
    denom = max(int(steps), 1)  # 总步数
    t = torch.tensor(  # 开始调用或表达式
        float(step + 1) / float(denom),  # 续行说明
        dtype=start.dtype,  # 续行说明
        device=start.device,  # 续行说明
    )  # 归一化进度张量
    start_u = max(0.0, min(float(start_progress), 0.25))  # 起始进度
    u = start_u + (1.0 - start_u) * _smootherstep_tensor(t)  # 平滑进度
    target = (1.0 - u) * start + u * goal  # 线性插值
    if step >= denom - 1:  # 末步
        target = goal.detach().clone()  # 精确落在终点
    return target.contiguous()  # 返回连续张量


def _cube_target(  # 计算立方体抓取目标
    obs: dict, args: argparse.Namespace, device: torch.device  # 续行说明
) -> torch.Tensor:  # 返回目标
    target = _object_pos(obs, "cube_pos", device)  # 读取立方体位置
    target = target.detach().clone()  # 脱离计算图
    target[2] += float(args.grasp_z_offset)  # 加抓取 Z 偏移
    return target  # 返回目标


def _goal_pos(obs: dict, device: torch.device) -> torch.Tensor:  # 读取抬升目标
    return _object_pos(obs, "target_pos", device)  # 返回目标位置


def _action_slices(env) -> ActionSlices:  # 解析动作切片
    layout = getattr(getattr(env, "robot", None), "_layout", None)  # 读取动作布局
    if layout is None:  # 布局缺失
        raise RuntimeError("Robot action layout is not initialized.")  # 抛出错误
    arm = None  # 机械臂切片
    gripper = None  # 夹爪切片
    for segment in layout.segments:  # 遍历动作分
        name = ".".join(str(part) for part in segment.name).lower()  # 拼接分名并转小写
        if arm is None and ("manipulator" in name or "arm" in name):  # 首个机械臂分
            arm = slice(segment.start, segment.stop)  # 记录机械臂切片
        if gripper is None and "gripper" in name:  # 首个夹爪分
            gripper = slice(segment.start, segment.stop)  # 记录夹爪切片
    if arm is None or gripper is None:  # 缺失切片
        raise RuntimeError("Expected one arm action segment and one gripper segment.")  # 抛出错误
    return ActionSlices(int(layout.total_dim), arm, gripper)  # 返回动作切片


def _has_tactile_contact(  # 判断是否满足触觉接触条件
    obs: dict,  # 观测字典参数
    args: argparse.Namespace,  # 命令行参数
    device: torch.device,  # 计算设备参数
    *,  # 仅关键字参数分隔
    min_alpha: float,  # 参数：min_alpha
) -> bool:  # 返回布尔值
    if float(min_alpha) < float(args.contact_min_alpha):  # 夹爪值不足
        return False  # 判定无接触
    return _tactile_contact(obs, device) > 0.0 or (  # 返回表达式
        _tactile_force_norm(obs, device) >= float(args.contact_force_threshold)  # 续行说明
    )  # 返回接触或力超阈值


def _tactile_contact(obs: dict, device: torch.device) -> float:  # 读取最大触觉接触
    tactile = obs.get("state", {}).get("gripper", {}).get("tactile")  # 触觉数据
    if not isinstance(tactile, dict):  # 非字典
        return 0.0  # 返回零
    contact = 0.0  # 接触最大值
    for value in tactile.values():  # 遍历触觉传感器
        if isinstance(value, dict) and "contact" in value:  # 含接触字段
            contact = max(contact, float(_any_vec(value["contact"], device).max()))  # 更新最大值
    return contact  # 返回接触值


def _tactile_force_norm(obs: dict, device: torch.device) -> float:  # 读取最大触觉力
    tactile = obs.get("state", {}).get("gripper", {}).get("tactile")  # 触觉数据
    if not isinstance(tactile, dict):  # 非字典
        return 0.0  # 返回零
    force_norm = 0.0  # 力最大值
    for value in tactile.values():  # 遍历触觉传感器
        if isinstance(value, dict) and "force_norm" in value:  # 含力字段
            force_norm = max(  # 开始调用或表达式
                force_norm, float(_any_vec(value["force_norm"], device).max())  # 续行说明
            )  # 更新最大值
    return force_norm  # 返回力值


def _gripper_action(  # 由 alpha 构造夹爪动作
    alpha: float, gripper_slice: slice, device: torch.device  # 续行说明
) -> torch.Tensor:  # 返回动作
    width = gripper_slice.stop - gripper_slice.start  # 动作宽度
    a = float(max(0.0, min(1.0, alpha)))  # 钳制 alpha
    if width == 2:  # 二指夹爪
        open_action = torch.tensor(UMI_OPEN_ACTION, dtype=torch.float32, device=device)  # 全开动作
        close_action = torch.tensor(  # 开始调用或表达式
            UMI_CLOSE_ACTION, dtype=torch.float32, device=device  # 续行说明
        )  # 闭合动作
        return torch.lerp(open_action, close_action, a)  # 插值返回
    return torch.full((width,), 2.0 * a - 1.0, dtype=torch.float32, device=device)  # 归一化动作


def _tcp_pos(obs: dict, device: torch.device) -> torch.Tensor:  # 读取 TCP 位置
    return _vec(obs["state"]["gripper"]["tcp_pos"], 3, device)  # 返回三维 TCP


def _eef_pos(obs: dict, device: torch.device) -> torch.Tensor:  # 读取末端位置
    return _vec(obs["state"]["manipulator"]["eef_pos"], 3, device)  # 返回三维末端位置


def _eef_quat(obs: dict, device: torch.device) -> torch.Tensor:  # 读取末端四元数
    return _quat_normalize(_vec(obs["state"]["manipulator"]["eef_quat"], 4, device))  # 归一化返回


def _object_pos(obs: dict, key: str, device: torch.device) -> torch.Tensor:  # 读取物体位置
    return _vec(obs["state"]["other"][key], 3, device)  # 返回三维物体位置


def _state_vec(obs: dict, group: str, key: str, device: torch.device) -> torch.Tensor:  # 读取状态向量
    return _any_vec(obs["state"][group][key], device)  # 返回展平向量


def _any_vec(value: torch.Tensor, device: torch.device) -> torch.Tensor:  # 转为展平张量
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device)  # 转为张量
    if tensor.ndim == 2:  # 二维批量
        tensor = tensor[0]  # 取首个样本
    return tensor.reshape(-1).contiguous()  # 展平返回


def _vec(value: torch.Tensor, width: int, device: torch.device) -> torch.Tensor:  # 截取指定宽度向量
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device)  # 转为张量
    if tensor.ndim == 2:  # 二维批量
        tensor = tensor[0]  # 取首个样本
    return tensor.reshape(-1)[:width].contiguous()  # 返回前 width 维


def _quat_normalize(quat: torch.Tensor) -> torch.Tensor:  # 归一化四元数
    return quat / torch.clamp(torch.linalg.norm(quat), min=1e-8)  # 除以范数防除零


def _smoothstep(x: float) -> float:  # 平滑步进函数
    x = float(max(0.0, min(1.0, x)))  # 钳制输入
    return x * x * (3.0 - 2.0 * x)  # 返回平滑值


def _smootherstep_tensor(x: torch.Tensor) -> torch.Tensor:  # 张量版 smootherstep
    x = torch.clamp(x, 0.0, 1.0)  # 钳制输入
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)  # 返回平滑值


def _fmt(vec: torch.Tensor) -> str:  # 格式化向量
    values = [float(v) for v in vec.detach().cpu().reshape(-1)]  # 转为数值列表
    return "[" + ",".join(f"{v:+.3f}" for v in values) + "]"  # 拼接字符串


if __name__ == "__main__":  # 作为脚本直接执行
    raise SystemExit(main())  # 运行 main 并退出
