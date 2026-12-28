"""Reusable planning helpers for automated data collection."""  # 模块文档字符串：可复用规划辅助
# 中文释义：自动化数据采集可复用的规划辅助模块。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
from collections.abc import Callable, Sequence  # 可调用对象与序列抽象基类
from dataclasses import dataclass  # 数据类装饰器

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算
from roboticstoolbox import mstraj  # Robotics Toolbox 的多段轨迹插值函数

VecTarget = Callable[[dict], torch.Tensor]  # 目标函数类型：观测 -> 目标张量
ReachedTarget = Callable[[dict, torch.Tensor, torch.Tensor], bool]  # 到达判定函数类型


@dataclass(frozen=True)  # 冻结数据类：指令不可变
class PlanCommand:  # 规划器发出的一条指令
    """One command emitted by a planner."""  # 文档字符串：一条规划指令
    # 中文释义：规划器发出的一条指令。

    target: torch.Tensor  # 目标位置
    grip: float  # 夹爪开合值
    control_arm: bool  # 是否控制机械臂
    goal: torch.Tensor  # 目标终点


@dataclass(frozen=True)  # 冻结数据类：原语不可变
class Primitive:  # 一个平滑闭环运动原语
    """One smooth closed-loop primitive."""  # 文档字符串：一个平滑闭环原语
    # 中文释义：一个平滑的闭环运动原语。

    name: str  # 原语名称
    target: VecTarget  # 目标位置函数
    steps: int  # 运动步数
    grip_start: float  # 起始夹爪值
    grip_end: float  # 结束夹爪值
    tolerance: float = 0.025  # 到达容差
    min_steps: int = 4  # 最少执行步数
    advance_on_timeout: bool = True  # 超时后是否推进
    via_target: VecTarget | None = None  # 途经点目标函数
    grip_phase_start: float = 0.0  # 夹爪变化起始相位
    grip_phase_end: float = 1.0  # 夹爪变化结束相位
    control_arm: bool = True  # 是否控制机械臂
    xy_tolerance: float | None = None  # XY 方向到达容差
    z_tolerance: float | None = None  # Z 方向到达容差
    reached: ReachedTarget | None = None  # 自定义到达判定函数

    def grip(self, step_idx: int) -> float:  # 计算原语内某步的夹爪值
        """Return the scalar gripper command for the primitive-local step."""  # 文档字符串：返回标量夹爪指令
        # 中文释义：返回原语内某一步对应的标量夹爪指令。
        raw = step_idx / max(float(self.steps - 1), 1.0)  # 归一化步进度
        start = max(0.0, min(1.0, self.grip_phase_start))  # 钳制起始相位
        end = max(start + 1e-6, min(1.0, self.grip_phase_end))  # 钳制结束相位并保证大于起始
        frac = smoothstep((raw - start) / (end - start))  # 在相位区间内做平滑插值
        return self.grip_start + (self.grip_end - self.grip_start) * frac  # 返回插值后的夹爪值


class PrimitivePlan:  # 原语序列执行器
    """Executes primitives sampled by Robotics Toolbox trajectories."""  # 文档字符串：执行 RTB 采样原语
    # 中文释义：执行由 Robotics Toolbox 轨迹采样的运动原语序列。

    def __init__(  # 构造原语规划
        self,  # 实例自身
        primitives: Sequence[Primitive],  # 有序原语序列
        *,  # 以下为仅关键字参数
        control_hz: float,  # 控制频率（赫兹）
        blend_time: float,  # 轨迹融合时间（秒）
    ) -> None:  # 无返回值
        """Create a plan from ordered primitives."""  # 文档字符串：由有序原语创建规划
        # 中文释义：由有序原语序列构建规划。
        if not primitives:  # 原语为空
            raise ValueError("Automated collection plan is empty.")  # 报错
        self._primitives = list(primitives)  # 保存原语列表
        self._dt = 1.0 / max(float(control_hz), 1e-6)  # 控制周期（秒）
        self._blend_time = max(0.0, float(blend_time))  # 轨迹融合时间（非负）
        self._idx = 0  # 当前原语索引
        self._local_step = 0  # 当前原语内的局部步数
        self._rtb_samples: torch.Tensor | None = None  # Robotics Toolbox 采样缓存
        self._rtb_goal: torch.Tensor | None = None  # 当前轨迹目标缓存
        self._last_target: torch.Tensor | None = None  # 上一目标缓存

    @property  # 只读属性装饰器
    def done(self) -> bool:  # 是否全部原语完成
        """Whether all primitives have completed."""  # 文档字符串：是否全部完成
        # 中文释义：所有原语是否已执行完毕。
        return self._idx >= len(self._primitives)  # 索引越界即完成

    @property  # 只读属性装饰器
    def current_name(self) -> str:  # 当前原语名称
        """Name of the active primitive."""  # 文档字符串：当前原语名
        # 中文释义：当前活动原语的名称。
        if self.done:  # 已完成
            return "done"  # 返回完成标记
        return self._primitives[self._idx].name  # 返回当前原语名

    def command(  # 生成本步规划指令
        self,  # 实例自身
        obs: dict,  # 观测字典
        current_pos: torch.Tensor | None = None,  # 可选当前 TCP 位置
    ) -> PlanCommand:  # 返回规划指令
        """Return the current TCP target and scalar grip command."""  # 文档字符串：返回目标与夹爪指令
        # 中文释义：返回当前 TCP 目标与标量夹爪指令。
        current_pos = tcp_pos(obs) if current_pos is None else current_pos  # 缺省时读 TCP 位置
        if self.done:  # 规划已完成
            return PlanCommand(  # 返回保持当前位置的指令
                target=current_pos,  # 目标为当前位置
                grip=0.0,  # 夹爪全开
                control_arm=True,  # 控制机械臂
                goal=current_pos,  # 目标终点即当前位置
            )  # 结束保持位置指令构造

        prim = self._primitives[self._idx]  # 取当前原语
        if not prim.control_arm:  # 该原语不控制机械臂
            target = (  # 目标保持上一目标或当前位置
                current_pos.detach().clone()  # 无上一目标时用当前位置
                if self._last_target is None  # 判断是否为首步
                else self._last_target.detach().clone()  # 否则复制上一目标
            )  # 结束目标条件表达式
            grip = prim.grip(self._local_step)  # 计算夹爪指令
            self._local_step += 1  # 局部步数加一
            if self._local_step >= prim.steps:  # 达到步数
                self._advance()  # 推进到下一原语
            self._last_target = target.detach().clone()  # 缓存目标
            return PlanCommand(  # 返回不控臂指令
                target=target,  # 目标
                grip=grip,  # 夹爪
                control_arm=False,  # 不控臂
                goal=target,  # 终点为目标
            )  # 结束不控臂指令构造

        if self._rtb_samples is None or self._rtb_goal is None:  # 需重新采样轨迹
            start = current_pos if self._last_target is None else self._last_target  # 轨迹起点
            via = prim.via_target(obs).detach().clone() if prim.via_target else None  # 可选途经点
            goal = prim.target(obs).detach().clone()  # 轨迹终点
            self._rtb_goal = goal  # 缓存终点
            self._rtb_samples = rtb_xyz_samples(  # 采样 XYZ 轨迹
                start=start.detach().clone(),  # 起点
                via=via,  # 途经点
                goal=goal,  # 终点
                steps=prim.steps,  # 步数
                dt=self._dt,  # 控制周期
                blend_time=self._blend_time,  # 融合时间
            )  # 结束轨迹采样调用

        sample_idx = min(self._local_step, self._rtb_samples.shape[0] - 1)  # 取当前采样点索引
        target = self._rtb_samples[sample_idx]  # 当前目标采样点
        grip = prim.grip(self._local_step)  # 计算夹爪指令
        self._local_step += 1  # 局部步数加一
        if prim.reached is None:  # 无自定义判定
            reached = primitive_reached(  # 用默认判定
                current_pos,  # 当前位置
                self._rtb_goal,  # 目标
                tolerance=prim.tolerance,  # 容差
                xy_tolerance=prim.xy_tolerance,  # XY 容差
                z_tolerance=prim.z_tolerance,  # Z 容差
            )  # 结束默认到达判定调用
        else:  # 使用自定义判定
            reached = prim.reached(obs, current_pos, self._rtb_goal)  # 调用自定义判定
        old_enough = self._local_step >= prim.min_steps  # 是否达到最少步数
        timed_out = prim.advance_on_timeout and self._local_step >= prim.steps  # 是否超时
        completed = timed_out or (old_enough and reached)  # 是否完成该原语
        goal = self._rtb_goal  # 当前终点
        if completed:  # 已完成
            self._advance()  # 推进下一原语
        self._last_target = current_pos.detach().clone() if completed else target.detach().clone()  # 缓存上一目标
        return PlanCommand(target=target, grip=grip, control_arm=True, goal=goal)  # 返回控臂指令

    def _advance(self) -> None:  # 推进到下一原语
        self._idx += 1  # 原语索引加一
        self._local_step = 0  # 局部步数归零
        self._rtb_samples = None  # 清空采样缓存
        self._rtb_goal = None  # 清空目标缓存


@dataclass(frozen=True)  # 冻结数据类：目标不可变
class ObjectTarget:  # 物体位置目标
    """Target that reads one object position from obs['state']['other']."""  # 文档字符串：读取物体位置
    # 中文释义：从 obs['state']['other'] 读取单个物体位置的目标。

    key: str  # 物体键名

    def __call__(self, obs: dict) -> torch.Tensor:  # 调用时计算物体位置
        """Return the object's world position."""  # 文档字符串：返回物体世界坐标
        # 中文释义：返回物体的世界坐标位置。
        return object_pos(obs, self.key)  # 读取物体位置


@dataclass(frozen=True)  # 冻结数据类：目标不可变
class OffsetTarget:  # 偏移目标
    """Target that adds a fixed XYZ offset to another target."""  # 文档字符串：叠加固定 XYZ 偏移
    # 中文释义：在另一目标上叠加固定 XYZ 偏移的目标。

    target: VecTarget  # 基础目标函数
    xyz: Sequence[float]  # XYZ 偏移

    def __call__(self, obs: dict) -> torch.Tensor:  # 调用时计算偏移目标
        """Return the shifted target position."""  # 文档字符串：返回偏移后位置
        # 中文释义：返回叠加偏移后的目标位置。
        base = self.target(obs)  # 计算基础目标
        offset = torch.tensor(tuple(self.xyz), dtype=base.dtype, device=base.device)  # 构造偏移张量
        return base + offset  # 返回叠加结果


class TransportTarget:  # 搬运目标辅助类
    """Target helper that places a held object center at a destination."""  # 文档字符串：把夹持物体放到目标点
    # 中文释义：把被夹持物体中心放置到目标位置的目标辅助类。

    def __init__(  # 构造搬运目标
        self,  # 实例自身
        held_key: str,  # 被夹持物体键名
        destination: VecTarget,  # 目标位置函数
        held_center_offset: Sequence[float],  # 物体中心相对偏移
        control_pos: VecTarget,  # 控制点位置函数
    ) -> None:  # 无返回值
        """Create a target for transporting one held object."""  # 文档字符串：创建搬运目标
        # 中文释义：为搬运一个被夹持物体创建目标。
        self._held_key = held_key  # 被夹持物体键名
        self._destination = destination  # 目标位置函数
        self._held_center_offset = tuple(float(v) for v in held_center_offset)  # 物体中心偏移
        self._control_pos = control_pos  # 控制点位置函数
        self._control_from_held: torch.Tensor | None = None  # 控制点相对物体的偏移缓存

    def __call__(self, obs: dict) -> torch.Tensor:  # 计算搬运 TCP 目标
        """Return a TCP target that moves the held object to the destination."""  # 文档字符串：把物体移到目标
        # 中文释义：返回把被夹持物体移到目标位置的 TCP 目标。
        held = object_pos(obs, self._held_key)  # 读取被夹持物体位置
        if self._control_from_held is None:  # 首次调用
            self._control_from_held = (self._control_pos(obs) - held).detach().clone()  # 缓存控制点相对偏移
        destination = self._destination(obs)  # 计算目标位置
        offset = torch.tensor(  # 构造物体中心偏移张量
            self._held_center_offset,  # 偏移值
            dtype=destination.dtype,  # 类型
            device=destination.device,  # 设备
        )  # 结束偏移张量构造
        return destination + offset + self._control_from_held  # 返回目标点 = 目标位置 + 中心偏移 + 相对偏移


class Planner:  # 规划器基类
    """Base class for automated data-collection planners."""  # 文档字符串：采集规划器基类
    # 中文释义：自动化数据采集规划器的基类。

    task = ""  # 任务名

    def __init__(self, args: argparse.Namespace, profile: object | None = None) -> None:  # 由参数与配置构造规划器
        """Create a planner from parsed CLI args and gripper profile."""  # 文档字符串：创建规划器
        # 中文释义：由解析后的命令行参数与夹爪配置创建规划器。
        self.args = args  # 保存参数
        self.profile = profile  # 保存夹爪配置

    def plan(self, obs: dict) -> PrimitivePlan:  # 构建当前回合原语规划
        """Build a sampled primitive plan for the current episode."""  # 文档字符串：构建采样原语规划
        # 中文释义：为当前回合构建一个采样原语规划。
        return PrimitivePlan(  # 构造并返回原语规划
            self.build_primitives(obs),  # 构建原语序列
            control_hz=self.args.control_hz,  # 控制频率
            blend_time=self.args.rtb_blend_time,  # 轨迹融合时间
        )  # 结束原语规划构造

    def build_primitives(self, obs: dict) -> Sequence[Primitive]:  # 构建有序原语序列
        """Return the ordered primitives for this planner."""  # 文档字符串：返回有序原语
        # 中文释义：返回该规划器的有序原语序列（子类实现）。
        raise NotImplementedError  # 抽象方法：未实现则报错

    @property  # 只读属性装饰器
    def control_pos(self) -> VecTarget:  # 闭环控制所用位置函数
        """Position used by the plan for closed-loop control."""  # 文档字符串：闭环控制位置
        # 中文释义：规划闭环控制所用的位置函数。
        if self.profile is not None and hasattr(self.profile, "control_pos"):  # 配置提供控制点
            return self.profile.control_pos  # 返回配置的控制点函数
        return tcp_pos  # 否则用 TCP 位置

    def tcp_target_for_control_target(  # 把控制点目标转为 TCP 目标
        self,  # 实例自身
        obs: dict,  # 观测字典
        control_target: torch.Tensor,  # 控制点目标
    ) -> torch.Tensor:  # 返回 TCP 目标
        """Return a TCP target for the planner's controlled point target."""  # 文档字符串：控制点目标转 TCP
        # 中文释义：把控制点目标转换为 TCP 目标。
        if self.profile is not None and hasattr(  # 配置提供转换函数
            self.profile,  # 配置对象
            "tcp_target_for_control_target",  # 待检查的方法名
        ):  # 结束 hasattr 参数列表
            return self.profile.tcp_target_for_control_target(obs, control_target)  # 调用配置的转换
        return control_target  # 否则原样返回

    def contact_target(self, target: VecTarget) -> VecTarget:  # 返回 TCP 坐标系接触目标
        """Return a contact target in the TCP frame used by the planner."""  # 文档字符串：接触目标
        # 中文释义：返回规划器所用 TCP 坐标系下的接触目标。
        return target  # 默认原样返回


def smoothstep(x: float) -> float:  # 计算平滑插值
    """Return a clamped smoothstep blend."""  # 文档字符串：返回钳制 smoothstep
    # 中文释义：返回钳制后的 smoothstep 平滑插值。
    x = float(max(0.0, min(1.0, x)))  # 钳制输入到 [0,1]
    return x * x * (3.0 - 2.0 * x)  # 计算 smoothstep 值


def primitive_reached(  # 判断原语目标是否到达
    current: torch.Tensor,  # 当前位置
    goal: torch.Tensor,  # 目标位置
    *,  # 以下为仅关键字参数
    tolerance: float,  # 整体容差
    xy_tolerance: float | None,  # XY 分轴容差
    z_tolerance: float | None,  # Z 分轴容差
) -> bool:  # 返回是否到达
    """Return whether a primitive target has been reached."""  # 文档字符串：是否到达
    # 中文释义：判断原语目标是否已到达。
    if xy_tolerance is None and z_tolerance is None:  # 未指定分轴容差
        return bool(torch.linalg.norm(current - goal) <= tolerance)  # 用整体欧氏距离判定
    delta = current - goal  # 计算位置差
    xy_ok = True  # XY 判定默认通过
    z_ok = True  # Z 判定默认通过
    if xy_tolerance is not None:  # 指定 XY 容差
        xy_ok = bool(torch.linalg.norm(delta[:2]) <= float(xy_tolerance))  # 判定 XY 距离
    if z_tolerance is not None:  # 指定 Z 容差
        z_ok = bool(torch.abs(delta[2]) <= float(z_tolerance))  # 判定 Z 距离
    return xy_ok and z_ok  # 返回分轴判定结果


def rtb_xyz_samples(  # 生成 Robotics Toolbox 轨迹采样
    start: torch.Tensor,  # 起点
    *,  # 以下为仅关键字参数
    via: torch.Tensor | None,  # 可选途经点
    goal: torch.Tensor,  # 终点
    steps: int,  # 采样步数
    dt: float,  # 采样周期
    blend_time: float,  # 融合时间
) -> torch.Tensor:  # 返回 XYZ 采样张量
    """Return XYZ samples generated by Robotics Toolbox ``mstraj``."""  # 文档字符串：返回 mstraj 采样
    # 中文释义：返回由 Robotics Toolbox mstraj 生成的 XYZ 采样序列。
    device = start.device  # 起点设备
    dtype = start.dtype  # 起点数据类型
    total_steps = max(2, int(steps))  # 总步数（至少 2）
    total_time = total_steps * float(dt)  # 总运动时间（秒）
    points = [goal] if via is None else [via, goal]  # 途经点序列
    viapoints = np.vstack([p.detach().cpu().numpy() for p in points])  # 途经点转为 NumPy 数组
    traj = mstraj(  # 调用 mstraj 生成多段轨迹
        viapoints,  # 途经点
        dt=float(dt),  # 控制周期
        tacc=min(float(blend_time), max(total_time * 0.25, float(dt))),  # 加速度段时长
        q0=start.detach().cpu().numpy(),  # 起始位形
        tsegment=segment_times(start, points, total_time),  # 各段时长
    )  # 结束 mstraj 调用
    samples = torch.as_tensor(traj.q, dtype=dtype, device=device)  # 轨迹采样转为张量
    if samples.ndim == 1:  # 一维则重塑为 N×3
        samples = samples.reshape(-1, 3)  # 重塑形状
    if samples.shape[0] < total_steps:  # 采样数不足
        pad = samples[-1:].expand(total_steps - samples.shape[0], -1)  # 复制末点补齐
        samples = torch.cat((samples, pad), dim=0)  # 拼接补齐
    return samples[:total_steps].contiguous()  # 返回前 total_steps 个采样


def segment_times(  # 按距离分配各段时长
    start: torch.Tensor,  # 起点
    points: Sequence[torch.Tensor],  # 途经/终点序列
    total_time: float,  # 总运动时间
) -> list[float]:  # 返回各段时长列表
    """Split total motion time over segments by distance."""  # 文档字符串：按距离分配时间
    # 中文释义：按距离比例把总运动时间分配到各段。
    positions = [start, *points]  # 位置序列（含起点）
    dists = [  # 逐段计算距离
        float(torch.linalg.norm(positions[i + 1] - positions[i]))  # 相邻两点欧氏距离
        for i in range(len(positions) - 1)  # 遍历相邻对
    ]  # 结束距离列表
    if len(dists) == 1:  # 仅一段
        return [float(total_time)]  # 全部时间给该段
    total_dist = sum(dists)  # 总距离
    if total_dist <= 1e-9:  # 总距离接近零
        weights = [1.0 / len(dists)] * len(dists)  # 均分权重
    else:  # 正常按距离分配
        raw = [dist / total_dist for dist in dists]  # 各段距离占比
        weights = [max(0.20, value) for value in raw]  # 每段至少保留 20%
        scale = sum(weights)  # 权重总和
        weights = [value / scale for value in weights]  # 归一化权重
    return [max(float(total_time) * weight, 1e-6) for weight in weights]  # 返回各段时长


def vec3(value: torch.Tensor, device: torch.device | None = None) -> torch.Tensor:  # 提取扁平 XYZ 张量
    """Return a flat XYZ tensor from a batched or unbatched value."""  # 文档字符串：返回扁平 XYZ
    # 中文释义：从批量或非批量值中提取扁平 XYZ 张量。
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device)  # 转为 float32 张量
    if tensor.ndim == 2:  # 若为二维批量
        tensor = tensor[0]  # 取首个样本
    return tensor.reshape(-1)[:3].contiguous()  # 展平并取前三维


def tcp_pos(obs: dict) -> torch.Tensor:  # 读取 TCP 位置
    """Return the observed TCP position."""  # 文档字符串：返回 TCP 位置
    # 中文释义：返回观测到的 TCP 位置。
    return vec3(obs["state"]["gripper"]["tcp_pos"])  # 读取夹爪 TCP 位置


def tcp_quat(obs: dict, device: torch.device | None = None) -> torch.Tensor:  # 读取 TCP 四元数
    """Return the observed TCP quaternion in WXYZ convention."""  # 文档字符串：返回 WXYZ 四元数
    # 中文释义：返回观测到的 WXYZ 约定 TCP 四元数。
    tensor = torch.as_tensor(  # 转为张量
        obs["state"]["gripper"]["tcp_quat"],  # 读取 TCP 四元数
        dtype=torch.float32,  # float32 类型
        device=device,  # 目标设备
    )  # 结束张量转换
    if tensor.ndim == 2:  # 二维批量
        tensor = tensor[0]  # 取首个样本
    return quat_normalize_wxyz(tensor.reshape(-1)[:4].contiguous())  # 取前四维并归一化


def object_pos(obs: dict, key: str) -> torch.Tensor:  # 读取单个物体位置
    """Return one object position from obs['state']['other']."""  # 文档字符串：返回物体位置
    # 中文释义：从 obs['state']['other'] 返回单个物体位置。
    return vec3(obs["state"]["other"][key])  # 读取指定物体位置


def quat_normalize_wxyz(quat: torch.Tensor) -> torch.Tensor:  # 归一化 WXYZ 四元数
    """Normalize a WXYZ quaternion."""  # 文档字符串：归一化四元数
    # 中文释义：归一化 WXYZ 四元数。
    return quat / torch.clamp(torch.linalg.norm(quat), min=1e-8)  # 除以范数（下限防除零）


def quat_conj_wxyz(quat: torch.Tensor) -> torch.Tensor:  # 计算 WXYZ 四元数共轭
    """Return the conjugate of a WXYZ quaternion."""  # 文档字符串：返回四元数共轭
    # 中文释义：返回 WXYZ 四元数的共轭。
    return torch.stack((quat[0], -quat[1], -quat[2], -quat[3]))  # 标量部不变、矢量部取反


def quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # 两 WXYZ 四元数相乘
    """Multiply two WXYZ quaternions."""  # 文档字符串：四元数乘法
    # 中文释义：两个 WXYZ 四元数相乘（哈密顿积）。
    aw, ax, ay, az = a.unbind()  # 解包 a 的分量
    bw, bx, by, bz = b.unbind()  # 解包 b 的分量
    return torch.stack(  # 按四元数乘法公式组合各分量
        (  # 四元数各分量元组
            aw * bw - ax * bx - ay * by - az * bz,  # 标量分量
            aw * bx + ax * bw + ay * bz - az * by,  # x 分量
            aw * by - ax * bz + ay * bw + az * bx,  # y 分量
            aw * bz + ax * by - ay * bx + az * bw,  # z 分量
        ),  # 结束分量元组
    )  # 结束 torch.stack 调用


def rpy_quat_wxyz(  # 由欧拉角构造 WXYZ 四元数
    roll: float,  # 滚转角（弧度）
    pitch: float,  # 俯仰角（弧度）
    yaw: float,  # 偏航角（弧度）
    device: torch.device,  # 目标设备
) -> torch.Tensor:  # 返回四元数张量
    """Return a WXYZ quaternion from roll, pitch, yaw radians."""  # 文档字符串：欧拉角转四元数
    # 中文释义：由滚转/俯仰/偏航角（弧度）构造 WXYZ 四元数。
    half_roll = torch.tensor(float(roll) * 0.5, dtype=torch.float32, device=device)  # 半滚转角
    half_pitch = torch.tensor(float(pitch) * 0.5, dtype=torch.float32, device=device)  # 半俯仰角
    half_yaw = torch.tensor(float(yaw) * 0.5, dtype=torch.float32, device=device)  # 半偏航角
    cr, sr = torch.cos(half_roll), torch.sin(half_roll)  # 滚转角余弦与正弦
    cp, sp = torch.cos(half_pitch), torch.sin(half_pitch)  # 俯仰角余弦与正弦
    cy, sy = torch.cos(half_yaw), torch.sin(half_yaw)  # 偏航角余弦与正弦
    return torch.stack(  # 按 ZYX 欧拉角转四元数公式组合
        (  # 四元数各分量元组
            cr * cp * cy + sr * sp * sy,  # 标量分量 w
            sr * cp * cy - cr * sp * sy,  # x 分量
            cr * sp * cy + sr * cp * sy,  # y 分量
            cr * cp * sy - sr * sp * cy,  # z 分量
        ),  # 结束分量元组
    )  # 结束 torch.stack 调用


def xyz_error(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:  # 计算总体/XY/Z 误差
    """Return total, XY, and Z absolute errors."""  # 文档字符串：返回三类绝对误差
    # 中文释义：返回总体、XY 与 Z 三个绝对误差。
    delta = a - b  # 位置差
    return (  # 返回三元组
        float(torch.linalg.norm(delta)),  # 总体欧氏误差
        float(torch.linalg.norm(delta[:2])),  # XY 平面误差
        float(torch.abs(delta[2])),  # Z 方向绝对误差
    )  # 结束误差元组
