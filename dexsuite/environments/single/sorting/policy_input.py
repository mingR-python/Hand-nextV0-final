"""把视觉检测结果整理为策略网络的定长输入。"""  # 模块文档字符串：策略输入整理

from __future__ import annotations  # 启用延迟注解求值

from collections.abc import Sequence  # 序列抽象基类，用于类型标注

import torch  # PyTorch 张量计算
from torch import nn  # 神经网络模块

from .layout import CLASSES, INSTANCES_PER_CLASS  # 导入物体类别与每类实例数
from .perception import Detection  # 导入视觉检测结果数据类

CLASS_COUNT = len(CLASSES)  # 类别数量
OBJECT_WIDTH = CLASS_COUNT + 4  # 每件物体的特征宽度 = 类别独热 + 坐标(3) + 有效位(1)
POLICY_INPUT_SIZE = CLASS_COUNT * (INSTANCES_PER_CLASS * OBJECT_WIDTH + 4)  # 策略输入总长度（物体特征 + 放置区特征）


def pack_policy_input(  # 打包策略网络输入
    objects: Sequence[Detection],  # 物体检测结果序列
    targets: Sequence[Detection],  # 放置区检测结果序列
    *,  # 以下为仅关键字参数
    device: str | torch.device = "cpu",  # 输出张量设备
) -> torch.Tensor:  # 返回定长输入张量
    """按类别写入独热编码、世界系坐标和有效位，缺失槽保留全零。"""  # 文档字符串：编码特征
    object_rows = torch.zeros((CLASS_COUNT * INSTANCES_PER_CLASS, OBJECT_WIDTH), dtype=torch.float32, device="cpu")  # 物体特征矩阵，初始全零
    target_rows = torch.zeros((CLASS_COUNT, 4), dtype=torch.float32, device="cpu")  # 放置区特征矩阵，初始全零

    for class_id in range(CLASS_COUNT):  # 遍历每个类别
        valid = [item for item in objects if item.class_id == class_id and item.position_m is not None]  # 筛选该类且有有效位置的检测
        # 正常场景每类最多两件。若产生额外轮廓，优先保留像素框较大的检测。
        biggest = sorted(valid, key=lambda item: -item.bbox_px[2] * item.bbox_px[3])[:INSTANCES_PER_CLASS]  # 按像素框面积降序取前 N 件
        for index, item in enumerate(sorted(biggest, key=lambda item: item.bbox_px[:2])):  # 按像素框左上角排序后枚举
            row = object_rows[class_id * INSTANCES_PER_CLASS + index]  # 定位该类第 index 件的特征行
            row[class_id] = 1  # 写入类别独热编码
            row[CLASS_COUNT:] = torch.tensor((*item.position_m, 1), dtype=torch.float32, device="cpu")  # 写入世界坐标和有效位

    for item in targets:  # 遍历放置区检测
        if item.position_m is not None:  # 若该放置区有有效位置
            target_rows[item.class_id] = torch.tensor((*item.position_m, 1), dtype=torch.float32, device="cpu")  # 写入坐标和有效位

    return torch.cat((object_rows.flatten(), target_rows.flatten())).unsqueeze(0).to(device)  # 拼接展平并加批次维后移到目标设备


def make_demo_policy(action_size: int) -> nn.Module:  # 构建演示策略网络
    """构建单次前向联调用的未训练小型策略网络。"""  # 文档字符串：小型策略网络
    return nn.Sequential(  # 顺序堆叠的多层感知机
        nn.Linear(POLICY_INPUT_SIZE, 96),  # 输入层：策略输入 → 96 维
        nn.ReLU(),  # 激活函数
        nn.Linear(96, 96),  # 隐藏层：96 → 96
        nn.ReLU(),  # 激活函数
        nn.Linear(96, action_size),  # 输出层：96 → 动作维度
    )  # 结束策略网络构造
