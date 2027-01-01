"""Action layout and dispatch helpers for robot controllers."""
# 中文释义：机器人控制器的动作布局与分发辅助函数。

from __future__ import annotations  # 启用延迟注解求值

from collections.abc import Iterable  # 可迭代对象抽象基类
from dataclasses import dataclass  # 数据类装饰器
from typing import Any  # 任意类型占位

import torch  # PyTorch 张量计算库
from gymnasium import spaces  # Gymnasium 空间定义

from dexsuite.utils.space_utils import box_numel, concat_box_bounds, float_box  # 导入 Box 元素数、边界拼接与 float Box 构造


@dataclass(frozen=True)  # 不可变数据类
class _ActionSegment:  # 动作向量中的连续分段
    """Contiguous section of a flat action vector."""
    # 中文释义：扁平动作向量的连续分段。

    start: int  # 分段起始索引
    stop: int  # 分段结束索引（不含）
    ctrl: Any  # 该分段所属控制器
    name: tuple[str, ...]  # 分段层级名称

    def width(self) -> int:  # 返回分段宽度
        """Return the dimensionality of this action segment."""
        # 中文释义：返回该分段的维度。
        return int(self.stop - self.start)  # 结束减起始即宽度


@dataclass  # 数据类
class ActionLayout:  # 动作布局
    """Validated layout for a flat, composite action vector."""
    # 中文释义：经过校验的扁平复合动作向量布局。

    segments: tuple[_ActionSegment, ...]  # 各分段
    total_dim: int  # 总维度

    def __post_init__(self) -> None:  # 初始化后校验并缓存
        """Validate segment structure and cache flat names."""
        # 中文释义：校验分段结构并缓存扁平名称。
        self._validate_contiguity()  # 校验连续性
        self._validate_dims()  # 校验维度
        self._flat_keys = tuple(".".join(seg.name) for seg in self.segments)  # 缓存各分段的点分名称

    def as_box(self) -> spaces.Box:  # 构造拼接后的动作空间
        """Return the concatenated Gymnasium action space."""
        # 中文释义：返回拼接后的 Gymnasium 动作空间。
        boxes: list[spaces.Box] = []  # 各控制器 Box 列表
        for seg in self.segments:  # 遍历分段
            sp = seg.ctrl.action_space()  # 取控制器动作空间
            if not isinstance(sp, spaces.Box):  # 非 Box 类型
                raise TypeError(  # 抛类型错误
                    f"Controller {type(seg.ctrl).__name__} must return spaces.Box",  # 错误信息：控制器必须返回 Box
                )  # 异常构造结束
            boxes.append(sp)  # 收集 Box
        low_cat, high_cat = concat_box_bounds(boxes)  # 拼接所有 Box 的边界

        return float_box(low_cat, high_cat, shape=(self.total_dim,))  # 生成总维度 float Box


    def flat_keys(self) -> tuple[str, ...]:  # 返回各分段名称
        """Return stable dotted names for each segment."""
        # 中文释义：返回每个分段稳定的点分名称。
        return self._flat_keys  # 返回缓存名称


    def views(self, action_2d: torch.Tensor) -> Iterable[torch.Tensor]:  # 按分段切出动作视图
        """Yield zero-copy per-segment views into a flat action tensor.

        Args:
            action_2d: Flat batched action tensor.
        """
        # 中文释义：对扁平动作张量按分段生成零拷贝视图。
        if action_2d.ndim == 1:  # 一维（单个动作）
            for seg in self.segments:  # 遍历分段
                yield action_2d[seg.start : seg.stop]  # 切片产生视图
        elif action_2d.ndim == 2:  # 二维（批量）
            for seg in self.segments:  # 遍历分段
                yield action_2d[:, seg.start : seg.stop]  # 按列切片
        else:  # 其他维度
            raise ValueError(f"Action must be 1D or 2D; got {action_2d.ndim}D")  # 报错

    def _validate_contiguity(self) -> None:  # 校验分段连续性
        """Check that segments exactly fill the flat action dimension."""
        # 中文释义：检查各分段恰好填满扁平动作维度。
        cur = 0  # 期望的当前起始位置
        for seg in self.segments:  # 遍历分段
            if seg.start != cur:  # 起始位置不连续
                raise ValueError(  # 抛值错误
                    f"Non-contiguous layout: expected start {cur}, got {seg.start}",  # 错误信息：起点不连续
                )  # 异常构造结束
            if seg.stop <= seg.start:  # 空或无效分段
                raise ValueError(  # 抛值错误
                    f"Empty/invalid segment {seg.name}: [{seg.start},{seg.stop})",  # 错误信息：分段为空或无效
                )  # 异常构造结束
            cur = seg.stop  # 更新期望位置
        if cur != self.total_dim:  # 总覆盖与声明维度不符
            raise ValueError(f"Layout covers 0..{cur}, but total_dim={self.total_dim}")  # 报错

    def _validate_dims(self) -> None:  # 校验分段维度
        """Check segment widths against controller action spaces."""
        # 中文释义：检查各分段宽度与控制器的动作空间维度一致。
        for seg in self.segments:  # 遍历分段
            sp = seg.ctrl.action_space()  # 取控制器动作空间
            need = seg.width()  # 分段声明宽度
            got = box_numel(sp)  # 动作空间元素数
            if need != got:  # 不匹配
                raise ValueError(  # 抛值错误
                    f"Segment {seg.name}: width {need} != controller action dim {got}",  # 错误信息：宽度不匹配
                )  # 异常构造结束


def _dims(ctrl: Any) -> int:  # 返回控制器动作维度
    """Return the flattened controller action-space dimension."""
    # 中文释义：返回控制器动作空间展平后的维度。
    sp = ctrl.action_space()  # 取动作空间
    return box_numel(sp)  # 返回元素数


def build_single_layout(*, arm_ctrl: Any, grip_ctrl: Any | None) -> ActionLayout:  # 构建单臂动作布局
    """Build a single-arm layout: manipulator, then optional gripper.

    Args:
        arm_ctrl: Manipulator controller for a single-arm robot.
        grip_ctrl: Gripper controller for a single-arm robot.
    """
    # 中文释义：构建单臂布局：机械臂在前，可选夹爪在后。
    segs: list[_ActionSegment] = []  # 分段列表
    cur = 0  # 当前位置

    w = _dims(arm_ctrl)  # 机械臂动作维度
    segs.append(  # 追加机械臂分段
        _ActionSegment(start=cur, stop=cur + w, ctrl=arm_ctrl, name=("manipulator",)),  # 构造机械臂分段
    )  # 机械臂分段追加结束
    cur += w  # 位置后移

    if grip_ctrl is not None:  # 存在夹爪控制器
        w = _dims(grip_ctrl)  # 夹爪动作维度
        segs.append(  # 追加夹爪分段
            _ActionSegment(start=cur, stop=cur + w, ctrl=grip_ctrl, name=("gripper",)),  # 构造夹爪分段
        )  # 夹爪分段追加结束
        cur += w  # 位置后移

    return ActionLayout(segments=tuple(segs), total_dim=cur)  # 返回布局


def build_bimanual_layout(  # 构建双臂动作布局
    *,  # 以下为仅关键字参数
    left_arm: Any,  # 左臂控制器
    left_grip: Any | None,  # 左夹爪控制器（可无）
    right_arm: Any,  # 右臂控制器
    right_grip: Any | None,  # 右夹爪控制器（可无）
) -> ActionLayout:  # 返回动作布局
    """Build a bimanual layout: left controls first, then right controls.

    Args:
        left_arm: Left manipulator controller.
        left_grip: Left gripper controller.
        right_arm: Right manipulator controller.
        right_grip: Right gripper controller.
    """
    # 中文释义：构建双臂布局：左侧控制在前，右侧控制在后。
    segs: list[_ActionSegment] = []  # 分段列表
    cur = 0  # 当前位置

    wl = _dims(left_arm)  # 左臂动作维度
    segs.append(  # 追加左臂分段
        _ActionSegment(  # 构造左臂分段
            start=cur,  # 起始位置
            stop=cur + wl,  # 结束位置 = 起始 + 左臂宽度
            ctrl=left_arm,  # 所属控制器
            name=("left", "manipulator"),  # 层级名称
        ),  # 左臂分段构造结束
    )  # 左臂分段追加结束
    cur += wl  # 位置后移

    if left_grip is not None:  # 存在左夹爪
        wlg = _dims(left_grip)  # 左夹爪动作维度
        segs.append(  # 追加左夹爪分段
            _ActionSegment(  # 构造左夹爪分段
                start=cur,  # 起始位置
                stop=cur + wlg,  # 结束位置 = 起始 + 左夹爪宽度
                ctrl=left_grip,  # 所属控制器
                name=("left", "gripper"),  # 层级名称
            ),  # 左夹爪分段构造结束
        )  # 左夹爪分段追加结束
        cur += wlg  # 位置后移

    wr = _dims(right_arm)  # 右臂动作维度
    segs.append(  # 追加右臂分段
        _ActionSegment(  # 构造右臂分段
            start=cur,  # 起始位置
            stop=cur + wr,  # 结束位置 = 起始 + 右臂宽度
            ctrl=right_arm,  # 所属控制器
            name=("right", "manipulator"),  # 层级名称
        ),  # 右臂分段构造结束
    )  # 右臂分段追加结束
    cur += wr  # 位置后移

    if right_grip is not None:  # 存在右夹爪
        wrg = _dims(right_grip)  # 右夹爪动作维度
        segs.append(  # 追加右夹爪分段
            _ActionSegment(  # 构造右夹爪分段
                start=cur,  # 起始位置
                stop=cur + wrg,  # 结束位置 = 起始 + 右夹爪宽度
                ctrl=right_grip,  # 所属控制器
                name=("right", "gripper"),  # 层级名称
            ),  # 右夹爪分段构造结束
        )  # 右夹爪分段追加结束
        cur += wrg  # 位置后移

    return ActionLayout(segments=tuple(segs), total_dim=cur)  # 返回布局


@torch.no_grad()  # 分发过程不记录梯度
def dispatch(layout: ActionLayout, action: torch.Tensor) -> None:  # 分发动作到各控制器
    """Forward flat action slices to their owning controllers.

    Args:
        layout: Action layout used to split the flat action tensor.
        action: Action tensor to validate or dispatch.
    """
    # 中文释义：把扁平动作的切片分发给各所属控制器。
    offs = 0  # 当前偏移
    for seg in layout.segments:  # 遍历分段
        view = action[..., offs : seg.stop]  # 取该分段切片视图
        seg.ctrl.step(view)  # 传给控制器执行一步
        offs = seg.stop  # 更新偏移
