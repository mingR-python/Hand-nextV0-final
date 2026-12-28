"""定义抓取示范的观测、动作和本地存储约定。"""

from __future__ import annotations  # 启用延迟注解求值

from pathlib import Path  # 路径操作

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算
from torch import nn  # 神经网络模块

from .grasp_expert import CONTACT_BITS, HOLD_STEPS, PHASES, longest_stable_hold  # 导入接触位、保持步数与阶段定义
from .layout import CLASSES  # 导入物体类别
from .policy_input import POLICY_INPUT_SIZE, pack_policy_input  # 导入策略输入长度与打包函数

SCHEMA_VERSION = 1  # 示范文件的格式版本号
ACTION_SIZE = 23  # 动作维度（7 维手臂 + 16 维手指）
OBSERVATION_SIZE = POLICY_INPUT_SIZE + ACTION_SIZE + len(CLASSES) + 3 + len(PHASES) + 1  # 观测维度 = 视觉 + 关节 + 类别 + 位置 + 阶段 + 进度


def policy_observation(objects, targets, arm_qpos, hand_qpos, selected, phase, progress):
    """拼接步前视觉、关节状态、初始选中物体和当前阶段。"""
    vision = pack_policy_input(objects, targets)[0]  # 打包视觉检测为定长向量（取批内首个）
    selected_class = torch.zeros(len(CLASSES), dtype=torch.float32, device="cpu")  # 类别独热向量，初始全零
    selected_class[selected.class_id] = 1  # 标记选中物体的类别
    phase_code = torch.zeros(len(PHASES), dtype=torch.float32, device="cpu")  # 阶段独热向量，初始全零
    phase_code[phase] = 1  # 标记当前阶段
    return torch.cat((  # 沿特征维拼接所有观测分量
        vision, arm_qpos.flatten().cpu(), hand_qpos.flatten().cpu(), selected_class,  # 视觉 + 手臂关节 + 手指关节 + 选中类别
        torch.tensor(selected.position_m, dtype=torch.float32, device="cpu"), phase_code,  # 选中物体位置 + 阶段编码
        torch.tensor([progress], dtype=torch.float32, device="cpu"),  # 当前阶段进度
    ))


def make_grasp_policy() -> nn.Module:
    """构建用视觉和机器人状态预测二十三维关节位置的策略。"""
    return nn.Sequential(  # 顺序堆叠的多层感知机
        nn.Linear(OBSERVATION_SIZE, 64), nn.ReLU(),  # 输入层 + 激活
        nn.Linear(64, 64), nn.ReLU(),  # 隐藏层 + 激活
        nn.Linear(64, ACTION_SIZE),  # 输出层到动作维度
    )


def _validate(data):
    count = len(data["actions"])  # 轨迹步数
    fields = {  # 每个字段期望的形状与数据类型
        "observations": ((count, OBSERVATION_SIZE), np.float32),  # 观测数组
        "actions": ((count, ACTION_SIZE), np.float32),  # 动作数组
        "lift_m": ((count,), np.float32),  # 抬升高度序列
        "contacts": ((count,), np.uint8),  # 接触位掩码序列
        "object_position_after_m": ((count, 3), np.float32),  # 每步后物体位置
        "class_id": ((), np.int64),  # 类别标量
        "seed": ((), np.int64),  # 随机种子标量
    }
    if data.keys() != fields.keys():  # 字段集合必须完全一致
        raise ValueError("示范文件字段与版本定义不一致。")  # 不一致则报错
    for name, (shape, dtype) in fields.items():  # 逐个校验字段
        value = data[name]  # 取出字段值
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():  # 形状/类型/数值任一不符
            raise ValueError(f"示范字段 {name} 的形状、类型或数值无效。")  # 报错
    if not (0 <= data["class_id"].item() < len(CLASSES) and data["seed"].item() >= 0):  # 类别越界或种子为负
        raise ValueError("示范的类别或随机种子无效。")  # 报错
    if np.any(data["contacts"] > sum(CONTACT_BITS.values())):  # 接触掩码超出允许位
        raise ValueError("示范的接触位掩码无效。")  # 报错
    if longest_stable_hold(data["lift_m"][-HOLD_STEPS:], data["contacts"][-HOLD_STEPS:]) != HOLD_STEPS:  # 末段未达稳定抬升
        raise ValueError("示范末段未达到稳定抬升标准。")  # 报错


def save_episode(path: Path, observations, actions, lift, contacts, positions, *, seed, class_id):
    """校验并保存观测与专家动作逐步对应的成功轨迹。"""
    data = {  # 组装示范数据字典
        "observations": np.asarray(observations, dtype=np.float32),  # 观测转 float32 数组
        "actions": np.asarray(actions, dtype=np.float32),  # 动作转 float32 数组
        "lift_m": np.asarray(lift, dtype=np.float32),  # 抬升序列
        "contacts": np.asarray(contacts, dtype=np.uint8),  # 接触掩码
        "object_position_after_m": np.asarray(positions, dtype=np.float32),  # 物体位置
        "seed": np.asarray(seed, dtype=np.int64),  # 种子
        "class_id": np.asarray(class_id, dtype=np.int64),  # 类别
    }
    _validate(data)  # 校验数据有效性
    temp = path.with_suffix(".tmp")  # 先写临时文件避免写坏正式文件
    try:  # 保存流程
        with temp.open("wb") as stream:  # 以二进制写打开临时文件
            np.savez_compressed(stream, **data)  # 压缩保存所有字段
        temp.replace(path)  # 原子替换到正式路径
    finally:  # 无论成功失败
        temp.unlink(missing_ok=True)  # 清理临时文件


def load_episode(path: Path) -> dict[str, np.ndarray]:
    """加载并验证一个成功回合，关闭文件后返回数组。"""
    with np.load(path, allow_pickle=False) as archive:  # 以只读方式加载（禁止反序列化对象）
        data = dict(archive)  # 转为字典
    _validate(data)  # 校验数据有效性
    return data  # 返回数据
