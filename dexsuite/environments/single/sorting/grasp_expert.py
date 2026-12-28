"""在桌面分类环境中用 Allegro 采集多指接触抓取示范。"""

from __future__ import annotations  # 启用延迟注解求值

from dataclasses import dataclass  # 数据类装饰器
from math import cos, sin  # 三角函数，用于偏航旋转

import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算

from dexsuite.utils.orientation_utils import quat_mul_wxyz_torch, yaw_quat_wxyz_torch  # 四元数乘法与偏航四元数

from .layout import CLASSES  # 导入物体类别

PHASES = ("接近", "下降", "闭合", "抬升", "保持")  # 抓取流程的五个阶段名称
PHASE_STEPS = (42, 30, 19, 24, 10)  # 各阶段的步数
LIFT_HEIGHT_M = 0.05  # 判定成功抬升的高度（米）
HOLD_STEPS = 10  # 稳定保持所需的连续步数
OPEN_HAND = {  # 手掌张开时各关节目标角（弧度）
    "mfj0": 0.3612, "mfj1": 0.6140, "mfj2": 0.7494, "mfj3": 0.5282,  # 中指的四个关节
    "thj0": 0.9342, "thj1": 1.0056, "thj2": 0.2956, "thj3": 1.5382,  # 拇指的四个关节
}
CLOSED_HAND = {  # 手掌闭合时各关节目标角（弧度）
    "mfj0": 0.3612, "mfj1": 0.6952, "mfj2": 0.8806, "mfj3": 0.6374,  # 中指闭合
    "thj0": 0.9457, "thj1": 0.7727, "thj2": 0.5349, "thj3": 1.1900,  # 拇指闭合
}
OPEN_SUPPORT = {  # 张开时侧向支撑指（食指/无名指）目标角
    "ffj0": 0.46656, "ffj1": 1.04205, "ffj2": 0.76138, "ffj3": 1.00696,  # 食指
    "rfj0": 0.30980, "rfj1": 0.89444, "rfj2": 1.08613, "rfj3": 0.85293,  # 无名指
}
CLOSED_SUPPORT = {  # 闭合时侧向支撑指目标角
    "ffj0": 0.27741, "ffj1": 0.90722, "ffj2": 1.13826, "ffj3": 0.53977,  # 食指
    "rfj0": 0.46519, "rfj1": 1.02090, "rfj2": 0.91036, "rfj3": 0.69751,  # 无名指
}
CONTACT_BITS = {"th": 1, "mf": 2, "ff": 4, "rf": 8}  # 各手指的接触位掩码值
OPPOSING_BITS = CONTACT_BITS["mf"] | CONTACT_BITS["ff"] | CONTACT_BITS["rf"]  # 与拇指对向的三指位掩码


@dataclass(frozen=True)  # 不可变数据类
class GraspProfile:  # 抓取参数配置
    """在抓型坐标中微调中心偏移、闭指幅度及末端偏航。"""

    dx: float = 0.0  # 抓取中心 x 向微调（米）
    dy: float = 0.0  # 抓取中心 y 向微调（米）
    dz: float = 0.0  # 抓取中心 z 向微调（米）
    closure: float = 1.0  # 闭指幅度（0~1，1 为完全闭合）
    yaw: float = 0.0  # 末端偏航角（弧度）
    side_support: bool = False  # 是否启用侧向支撑指
    lift: float = 0.11  # 抬升高度增量（米）


@dataclass(frozen=True)  # 不可变数据类
class GraspStep:  # 单个规划步
    phase: int  # 所处阶段编号
    progress: float  # 阶段内进度（0~1）
    action: torch.Tensor  # 该步的关节动作


def longest_stable_hold(heights, contacts) -> int:
    """统计物体达到抬升高度且拇指与至少另一指同时接触的连续步数。"""
    best = run = 0  # 历史最长与当前连续计数
    for height, fingers in zip(heights, contacts, strict=True):  # 逐帧检查高度与接触
        opposed = fingers & CONTACT_BITS["th"] and fingers & OPPOSING_BITS  # 拇指与至少一指同时接触
        run = run + 1 if height >= LIFT_HEIGHT_M and opposed else 0  # 满足抬升与对指则累加，否则清零
        best = max(best, run)  # 更新最长连续
    return best  # 返回最长连续步数


def named_hand_targets(names, *, closed: bool, side_support: bool = False) -> list[float]:
    """按仿真实际关节顺序排列历史夹持抓型。"""
    posture = CLOSED_HAND if closed else OPEN_HAND  # 按闭合/张开选择基准抓型
    if side_support:  # 若启用侧向支撑
        posture = posture | (CLOSED_SUPPORT if closed else OPEN_SUPPORT)  # 合并支撑指关节角
    return [posture.get(name, 0.0) for name in names]  # 按关节名顺序取目标角，缺省填 0


def joint_names(entity) -> tuple[str, ...]:
    """按动作张量的本地自由度次序取得关节名。"""
    joints = sorted(  # 对单自由度关节排序
        (joint for joint in entity.joints if joint.n_dofs == 1),  # 只取单自由度关节
        key=lambda joint: joint.dofs_idx_local[0],  # 按本地自由度索引排序
    )
    return tuple(joint.name for joint in joints)  # 返回关节名元组


def rank_detections(objects, class_id: int, color_id: int | None = None):
    """按视觉位置优先尝试接近历史抓取参考位置的同类物体。"""
    candidates = [  # 筛选同类（可选同色）且有位置的检测
        item for item in objects  # 遍历检测
        if item.class_id == class_id  # 形状匹配
        and (color_id is None or getattr(item, "color_id", 0) == color_id)  # 颜色匹配（未指定则忽略）
        and item.position_m is not None  # 位置有效
    ]  # 候选列表
    return sorted(  # 按与参考点 (0.36, 0.03) 的距离升序排序
        candidates, key=lambda item: (item.position_m[0] - 0.36)**2 + (item.position_m[1] - 0.03)**2,  # 距离平方作为排序键
    )


def match_reference(env, detection):
    """仅为成功评估匹配被选中的仿真实体，距离过大时拒绝关联。"""
    count = env.instances_per_class  # 每类实例数
    first = detection.class_id * count  # 该类实例在实体列表中的起始索引
    candidates = env.objects[first:first + count]  # 取出该类候选实体
    initial = torch.as_tensor(detection.position_m, device=env.device)  # 检测位置转张量
    ranked = [  # 计算每个候选实体与检测位置的距离
        (float(torch.linalg.vector_norm(entity.get_pos() - initial)), entity)  # 距离 + 实体
        for entity in candidates  # 遍历候选
    ]
    error, entity = min(ranked, key=lambda item: item[0])  # 取距离最小的实体
    return entity if error <= 0.02 else None  # 距离超 2 厘米则拒绝关联


def grasp_contacts(hand, object_entity) -> int:
    """用位掩码记录四根手指与所选物体的接触。"""
    contacts = hand.get_contacts(with_entity=object_entity)  # 获取手与物体的接触对
    links = set(contacts["link_a"].cpu().tolist()) | set(contacts["link_b"].cpu().tolist())  # 收集参与接触的连杆索引
    flags = 0  # 初始化接触位掩码
    for link in hand.links:  # 遍历手的所有连杆
        if link.idx in links:  # 若该连杆参与接触
            flags |= CONTACT_BITS.get(link.name.split("_", 1)[0], 0)  # 按连杆名前缀设置对应手指位
    return flags  # 返回接触掩码


class GraspExpert:  # 抓取专家规划器
    """从一个视觉检测规划联动关节位置指令。"""

    def __init__(self, env, obs):
        self.device = env.device  # 记录计算设备
        self.arm = env.robot.arm_ent  # 机械臂实体
        self.link = self.arm.get_link(env.robot.manip.end_link)  # 末端连杆
        self.arm_names = joint_names(self.arm)  # 手臂关节名
        self.hand_names = joint_names(env.robot.hand_ent)  # 手关节名
        self.qpos = self.arm.get_qpos().clone()  # 当前手臂关节角
        self.initial_eef = obs["state"]["manipulator"]["eef_pos"].flatten().clone()  # 初始末端位置
        self.initial_quat = obs["state"]["manipulator"]["eef_quat"].flatten().clone()  # 初始末端姿态
        self.low = torch.as_tensor(env.action_space.low, device=self.device)  # 动作下界
        self.high = torch.as_tensor(env.action_space.high, device=self.device)  # 动作上界
        self.table_z = env.table_z  # 桌面高度

    def plan(self, detection, profile: GraspProfile) -> list[GraspStep] | None:
        """求解接近、下降、闭合、抬升、保持各阶段，遇到不可达点时返回空。"""
        c, s = cos(profile.yaw), sin(profile.yaw)  # 偏航角的余弦与正弦
        x, y, z = detection.position_m  # 解包检测位置
        # 平整桌面上的物体保持直立，用类别半高与深度估计共同限制夹持高度。
        tabletop_center = self.table_z + CLASSES[detection.class_id].height / 2  # 物体中心理论高度
        z = max(tabletop_center - 0.003, min(tabletop_center + 0.003, z))  # 把深度估计夹在理论高度附近
        dx, dy = -0.058 + profile.dx, -0.034 + profile.dy  # 抓取点相对物体中心的偏移
        grasp = torch.tensor(  # 计算抓取目标位置
            [x + c * dx - s * dy, y + s * dx + c * dy, z + 0.125 + profile.dz],  # 应用偏航旋转与高度偏移
            device=self.device,
        )
        upper = grasp + torch.tensor([0, 0, 0.14], device=self.device)  # 抓取点上方的接近点
        lifted = grasp + torch.tensor([0, 0, profile.lift], device=self.device)  # 抬升后的目标点
        yaw = torch.as_tensor(profile.yaw, device=self.device)  # 偏航角转张量
        quat = quat_mul_wxyz_torch(yaw_quat_wxyz_torch(yaw), self.initial_quat)  # 在初始姿态上叠加偏航
        opened = torch.tensor(  # 张开手的关节目标
            named_hand_targets(self.hand_names, closed=False, side_support=profile.side_support),  # 按关节顺序取张开抓型
            device=self.device,
        )
        closed = torch.tensor(  # 闭合手的关节目标
            named_hand_targets(self.hand_names, closed=True, side_support=profile.side_support),  # 按关节顺序取闭合抓型
            device=self.device,
        )
        finished_grip = opened.lerp(closed, profile.closure)  # 按闭指幅度插值得到最终抓型
        segment_positions = (upper, grasp, grasp, lifted, lifted)  # 各阶段的末端目标位置
        start = self.initial_eef  # 初始位置
        qpos = self.qpos  # 初始关节角
        plan = []  # 初始化规划步列表
        for phase, (end, count) in enumerate(zip(segment_positions, PHASE_STEPS, strict=True)):  # 遍历五个阶段
            for i in range(1, count + 1):  # 阶段内逐步规划
                progress = i / count  # 阶段内进度
                blend = progress * progress * (3 - 2 * progress)  # smoothstep 平滑插值系数
                hand = opened if phase < 2 else finished_grip  # 下降前保持张开，之后用最终抓型
                if phase == 2:  # 闭合阶段
                    hand = opened.lerp(finished_grip, blend)  # 手指随进度逐步闭合
                if phase in (0, 1, 3):  # 接近、下降、抬升阶段需要 IK
                    angle = yaw_quat_wxyz_torch(yaw * blend) if phase == 0 else None  # 仅在接近阶段渐进旋转偏航
                    end_quat = quat_mul_wxyz_torch(angle, self.initial_quat) if angle is not None else quat  # 确定目标姿态
                    qpos, error = self.arm.inverse_kinematics(  # 求解逆运动学
                        self.link, pos=start.lerp(end, blend), quat=end_quat, init_qpos=qpos,  # 插值目标位姿与初始猜测
                        max_samples=1, max_solver_iters=40, pos_tol=0.001, rot_tol=0.012,  # 求解参数
                        return_error=True,  # 返回残差
                    )
                    if not torch.isfinite(qpos).all() or error[:3].norm() > 0.004 or error[3:].norm() > 0.035:  # 解无效或误差超限
                        return None  # 规划失败返回空
                action = torch.cat((qpos, hand)).clamp(self.low, self.high)  # 拼接手臂与手指动作并裁剪到界内
                plan.append(GraspStep(phase, progress, action))  # 记录该步
            start = end  # 更新下一阶段的起点
        return plan  # 返回完整规划
