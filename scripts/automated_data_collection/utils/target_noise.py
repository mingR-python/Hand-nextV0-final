"""Shared low-frequency target noise for automated data collection."""  # 模块文档字符串：低频目标扰动
# 中文释义：自动化数据采集共用的低频目标扰动（噪声）模块。

from __future__ import annotations  # 启用延迟注解求值

import argparse  # 命令行参数解析
from dataclasses import dataclass  # 数据类装饰器

import torch  # PyTorch 张量计算


@dataclass  # 数据类装饰器，自动生成初始化等方法
class TargetNoiseState:  # 单个回合的目标扰动状态类
    # 中文释义：保存并重采样单个回合的平滑目标扰动。
    """Hold and resample smooth target perturbations for one episode.

    The perturbation is applied to scripted Cartesian targets before the
    controller converts them into actions. Holding each sampled offset for
    several control steps gives trajectory diversity without adding white-noise
    jitter to every `env.step(action)` command.
    """
    # 中文释义：保存并重采样单个回合的平滑目标扰动。扰动在控制器把脚本化的笛卡尔目标转换为动作之前施加，
    # 每次采样得到的偏移会保持若干个控制步，从而在引入轨迹多样性的同时避免给每一步动作叠加白噪声抖动。

    xy_std: float  # XY 方向扰动标准差（米）
    z_std: float  # Z 方向扰动标准差（米）
    hold_steps: int  # 每个采样偏移保持的控制步数
    max_xy: float  # XY 方向偏移的绝对上限（米）
    max_z: float  # Z 方向偏移的绝对上限（米）
    phases: tuple[str, ...]  # 允许施加扰动的阶段名子串元组
    generator: torch.Generator | None = None  # 随机数生成器（惰性创建）
    generator_seed: int | None = None  # 随机数生成器种子
    generator_device: str | None = None  # 随机数生成器当前所在设备名
    offset: torch.Tensor | None = None  # 当前保持的扰动偏移
    remaining: int = 0  # 当前偏移剩余保持步数

    @classmethod  # 类方法装饰器
    def from_args(cls, args: argparse.Namespace, *, episode: int) -> TargetNoiseState:  # 由 CLI 参数构建状态
        """Build a per-episode noise state from parsed CLI arguments."""  # 文档字符串：构建每回合噪声状态
        # 中文释义：从解析后的命令行参数构建每个回合独立的噪声状态。
        seed = getattr(args, "target_noise_seed", None)  # 读取噪声种子参数
        xy_std = max(float(getattr(args, "target_noise_xy_std", 0.0)), 0.0)  # 读取并钳制 XY 标准差为非负
        z_std = max(float(getattr(args, "target_noise_z_std", 0.0)), 0.0)  # 读取并钳制 Z 标准差为非负
        phases = tuple(  # 解析逗号分隔的阶段名列表
            part.strip().lower()  # 去除空白并转小写
            for part in str(getattr(args, "target_noise_phases", "")).split(",")  # 按逗号拆分
            if part.strip()  # 过滤空串
        )  # 结束阶段元组构造
        return cls(  # 构造并返回噪声状态
            xy_std=xy_std,  # XY 标准差
            z_std=z_std,  # Z 标准差
            hold_steps=max(int(getattr(args, "target_noise_hold_steps", 12)), 1),  # 保持步数（至少 1）
            max_xy=max(float(getattr(args, "target_noise_max_xy", 0.015)), 0.0),  # XY 上限
            max_z=max(float(getattr(args, "target_noise_max_z", 0.010)), 0.0),  # Z 上限
            phases=phases,  # 阶段列表
            generator_seed=None if seed is None else int(seed) + int(episode),  # 按回合叠加种子
        )  # 结束构造参数

    @property  # 只读属性装饰器
    def enabled(self) -> bool:  # 判断扰动是否启用
        """Return whether this state will perturb selected phases."""  # 文档字符串：是否扰动选定阶段
        # 中文释义：判断该状态是否会扰动选定阶段。
        return (self.xy_std > 0.0 or self.z_std > 0.0) and bool(self.phases)  # 标准差为正且阶段非空才启用

    def apply(self, target: torch.Tensor, phase: str, *, final: bool = False) -> torch.Tensor:  # 对目标施加扰动
        # 中文释义：当 phase 命中时返回带扰动的目标。
        """Return a perturbed target when `phase` is selected.

        Args:
            target: Unperturbed Cartesian target.
            phase: Name of the active scripted phase.
            final: Whether this target is the final sample of a segment.

        Returns:
            The original target or a target plus a held offset.
        """
        # 中文释义：当 phase 命中时返回带扰动的目标；否则返回原目标。
        if not self.enabled or final or not self._phase_enabled(phase):  # 未启用 / 末点 / 阶段不命中
            return target  # 原样返回目标
        if self.offset is None or self.remaining <= 0:  # 尚无偏移或保持步数耗尽
            self.offset = self._sample_offset(target)  # 重新采样一个偏移
            self.remaining = self.hold_steps  # 重置保持步数
        self.remaining -= 1  # 保持步数递减
        return (target + self.offset.to(dtype=target.dtype, device=target.device)).contiguous()  # 返回叠加偏移后的目标

    def _phase_enabled(self, phase: str) -> bool:  # 判断阶段是否命中扰动
        phase_name = phase.lower()  # 阶段名转小写
        return "all" in self.phases or any(token in phase_name for token in self.phases)  # 全选或子串匹配

    def _sample_offset(self, target: torch.Tensor) -> torch.Tensor:  # 采样一个新偏移
        generator = self._generator_for(target.device)  # 获取目标设备对应的生成器
        sample = torch.randn(  # 采样三维标准正态噪声
            3,  # 三维向量
            dtype=torch.float32,  # float32 类型
            device=target.device,  # 目标所在设备
            generator=generator,  # 指定生成器
        )  # 结束随机采样参数
        sample[0:2] *= self.xy_std  # XY 分量乘标准差
        sample[2] *= self.z_std  # Z 分量乘标准差
        sample[0:2] = sample[0:2].clamp(-self.max_xy, self.max_xy)  # XY 分量裁剪到上限
        sample[2] = sample[2].clamp(-self.max_z, self.max_z)  # Z 分量裁剪到上限
        return sample  # 返回采样偏移

    def _generator_for(self, device: torch.device) -> torch.Generator | None:  # 获取指定设备的生成器
        if self.generator_seed is None:  # 无种子则不用确定性生成器
            return None  # 返回空表示使用全局随机源
        device_name = str(device)  # 设备名转字符串
        if self.generator is None or self.generator_device != device_name:  # 生成器不存在或设备变化
            self.generator = torch.Generator(device=device_name)  # 在指定设备创建生成器
            self.generator.manual_seed(self.generator_seed)  # 设定种子
            self.generator_device = device_name  # 记录设备名
        return self.generator  # 返回生成器


def add_target_noise_args(parser: argparse.ArgumentParser) -> None:  # 注册目标扰动 CLI 参数
    """Register shared target-noise CLI flags."""  # 文档字符串：注册共用目标扰动参数
    # 中文释义：注册共用的目标扰动命令行参数。
    parser.add_argument(  # 注册 XY 标准差参数
        "--target-noise-xy-std",  # 参数名：XY 方向噪声标准差
        type=float,  # 参数类型为浮点
        default=0.0,  # 默认不施加噪声
        help="Low-frequency target noise stddev for XY during selected phases, in meters.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 注册 Z 标准差参数
        "--target-noise-z-std",  # 参数名：Z 方向噪声标准差
        type=float,  # 参数类型为浮点
        default=0.0,  # 默认不施加噪声
        help="Low-frequency target noise stddev for Z during selected phases, in meters.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 注册保持步数参数
        "--target-noise-hold-steps",  # 参数名：保持步数
        type=int,  # 参数类型为整数
        default=12,  # 默认保持 12 步
        help="Number of control steps to hold each sampled target-noise offset.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 注册 XY 上限参数
        "--target-noise-max-xy",  # 参数名：XY 偏移上限
        type=float,  # 参数类型为浮点
        default=0.015,  # 默认上限 0.015 米
        help="Absolute clamp for target-noise XY offset, in meters.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 注册 Z 上限参数
        "--target-noise-max-z",  # 参数名：Z 偏移上限
        type=float,  # 参数类型为浮点
        default=0.010,  # 默认上限 0.010 米
        help="Absolute clamp for target-noise Z offset, in meters.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 注册阶段名列表参数
        "--target-noise-phases",  # 参数名：生效阶段列表
        default="lift,transport,retreat",  # 默认在抬起、搬运、撤离阶段生效
        help="Comma-separated phase-name substrings where target noise is active.",  # 帮助文本
    )  # 结束该参数注册
    parser.add_argument(  # 注册种子参数
        "--target-noise-seed",  # 参数名：基础随机种子
        type=int,  # 参数类型为整数
        default=None,  # 默认不固定种子
        help="Optional base seed for deterministic target-noise offsets.",  # 帮助文本
    )  # 结束该参数注册
