"""Single-arm safe environment.

A safe (Artiverse asset) stands in the +x/+y quadrant with its door facing -y. The door is bolted
until the lever handle has been turned a quarter turn; the robot must turn the handle, then swing
the door open.
"""
# 模块文档字符串：单臂保险箱环境。保险箱位于 +x/+y 象限、门朝向 -y；门被插销锁住，需先转动手柄四分之一圈解锁，再开门

from __future__ import annotations  # 启用延迟注解求值

import math  # 数学函数库（圆周率等）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资产文件路径
from dexsuite.utils.articulation_utils import joint_q, quat_rotate_wxyz, set_joint_dynamics, set_joint_q  # 关节工具：读角度、四元数旋转、设关节动力学、设关节角
from dexsuite.utils.randomizers import YawRandomizer, sample_around_point_xy  # 偏航随机器与平面随机采样

SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 2  # 每步子步数
HORIZON = 600  # 回合最大步数

TABLE_Z = -0.006  # 桌面高度（竞技场使桌面顶部略低于 z=0）
NOSLIP_ITERATIONS = 5  # 无滑移迭代次数（增强静摩擦求解）

SAFE_XY = (0.58, 0.60)  # 保险箱桌面中心坐标
SAFE_BAND_XY = 0.03  # 保险箱采样带宽（米）
SAFE_YAW_JITTER_DEG = 10.0  # 保险箱偏航抖动幅度（度，0 表示门朝向 -y）
SAFE_Z = TABLE_Z + 0.30  # 保险箱高度（脚底贴桌面）

DOOR_JOINT = "joint_2_to_1"  # 门关节名
HANDLE_JOINT = "joint_3_to_2"  # 手柄关节名
DIAL_JOINT = "joint_4_to_2"  # 表盘关节名
DOOR_LINK = "link_2_door"  # 门连杆名
HANDLE_LINK = "link_3_handle"  # 手柄连杆名
DOOR_EDGE_LOCAL = (-0.272, 0.0287, 0.0)  # 门板自由边局部位置（门连杆坐标系）
DOOR_MAX = math.pi / 2  # 门最大开度（弧度，90 度）

# Bolt: the door dof carries a large Coulomb friction until the handle has turned UNLOCK_TURN
# 插销说明：门自由度携带较大库仑摩擦，直到手柄转动 UNLOCK_TURN 后解锁
LOCKED_FRICTION = 1.0e4  # 锁定摩擦力（可抵抗 1000 N m 推力）
UNLOCKED_FRICTION = 3.0  # 解锁后摩擦力
UNLOCK_TURN = math.pi / 2  # 解锁所需手柄转角（弧度，四分之一圈）

# Success
# 成功判定
DOOR_OPEN_MIN = math.pi / 4  # 成功开门最小角度（弧度，45 度）


@register_env("open_safe")  # 注册名为 open_safe 的环境
class OpenSafeEnv(BaseEnv):  # 开保险箱环境类
    """Turn the handle a quarter turn, then open the safe door."""
    # 类文档字符串：转动手柄四分之一圈，然后打开保险箱门

    VIEWER_SHADOWS = False  # 关闭交互视口阴影

    def __init__(self, *, robot, cameras, sim, render_mode: str | None, seed: int | None = None, **scene_kw):  # 构造函数
        if int(sim.n_envs) != 1:  # 该任务切换共享门摩擦，仅支持单环境
            raise ValueError("open_safe switches one shared door friction (the bolt); it supports n_envs=1 only")  # 多环境则报错
        scene_kw.setdefault("rigid_options", gs.options.RigidOptions(noslip_iterations=NOSLIP_ITERATIONS))  # 设置无滑移刚体选项
        super().__init__(  # 调用父类初始化
            robot_options=robot,  # 机器人配置
            cameras_options=cameras,  # 相机配置
            sim_options=sim,  # 仿真配置
            render_mode=render_mode,  # 渲染模式
            seed=seed,  # 随机种子
            sim_dt=SIM_DT,  # 仿真时间步长
            substeps=SUBSTEPS,  # 子步数
            horizon=HORIZON,  # 回合最大步数
            **scene_kw,  # 透传额外场景参数
        )

    def _setup_scene(self) -> None:  # 场景搭建钩子
        self.safe = self.scene.add_entity(  # 添加保险箱实体
            gs.morphs.URDF(  # 用 URDF 描述保险箱
                file=str(get_object_path("task/safe")),  # 保险箱资产文件
                fixed=True,  # 固定底座
                pos=(SAFE_XY[0], SAFE_XY[1], SAFE_Z),  # 初始位置
                default_armature=1e-3,  # 默认电枢阻尼
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self._unlocked = False  # 解锁标志

    def _on_episode_start(self, envs_idx) -> None:  # 回合开始钩子
        pos = sample_around_point_xy(SAFE_XY, band_xy=SAFE_BAND_XY, z=SAFE_Z, env_idx=envs_idx)  # 在保险箱点附近采样位置
        jitter = math.radians(SAFE_YAW_JITTER_DEG)  # 抖动角转弧度
        quat = YawRandomizer(yaw_range=(-jitter, jitter)).quat(env_idx=envs_idx)  # 生成偏航随机姿态
        self.safe.set_pos(pos, envs_idx=envs_idx)  # 设置保险箱位置
        self.safe.set_quat(quat, envs_idx=envs_idx)  # 设置保险箱姿态
        for name in (DOOR_JOINT, HANDLE_JOINT, DIAL_JOINT):  # 遍历门、手柄、表盘关节
            set_joint_q(self.safe, name, 0.0, envs_idx)  # 各关节复位到 0
        set_joint_dynamics(self.safe, DOOR_JOINT, friction=LOCKED_FRICTION)  # 设置门关节为锁定摩擦
        self._unlocked = False  # 复位解锁标志

    def _step(self) -> None:  # 控制步钩子
        if self._unlocked:  # 已解锁则不再处理
            return
        turn = float(joint_q(self.safe, HANDLE_JOINT).abs().max())  # 取手柄转角的绝对最大值
        if turn >= UNLOCK_TURN:  # 转角达到解锁阈值
            set_joint_dynamics(self.safe, DOOR_JOINT, friction=UNLOCKED_FRICTION)  # 将门摩擦改为解锁值
            self._unlocked = True  # 标记已解锁

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测钩子
        handle_q = joint_q(self.safe, HANDLE_JOINT)  # 手柄角度
        door_q = joint_q(self.safe, DOOR_JOINT)  # 门角度
        door = self.safe.get_link(DOOR_LINK)  # 获取门连杆
        door_pos, door_quat = door.get_pos(), door.get_quat()  # 门位置与姿态
        edge_local = torch.tensor(DOOR_EDGE_LOCAL, dtype=door_pos.dtype, device=door_pos.device).expand_as(door_pos)  # 门边局部偏移并广播
        unlocked = torch.full_like(door_q, float(self._unlocked))  # 解锁标志张量
        return {  # 返回额外观测字典
            "safe_pos": self.safe.get_pos(),  # 保险箱位置
            "safe_quat": self.safe.get_quat(),  # 保险箱姿态
            "handle_q": handle_q,  # 手柄角度
            "handle_turn": handle_q.abs(),  # 手柄转角绝对值
            "handle_pos": self.safe.get_link(HANDLE_LINK).get_pos(),  # 手柄位置
            "door_q": door_q,  # 门角度
            "door_frac": (door_q / DOOR_MAX).clamp(0.0, 1.0),  # 门开度比例（0~1）
            "door_pos": door_pos,  # 门位置
            "door_quat": door_quat,  # 门姿态
            "door_edge_pos": door_pos + quat_rotate_wxyz(door_quat, edge_local),  # 门自由边世界位置
            "dial_q": joint_q(self.safe, DIAL_JOINT),  # 表盘角度
            "unlocked": unlocked,  # 解锁标志
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        other = obs["state"]["other"]  # 取额外观测
        unlocked = (other["handle_turn"][..., 0] >= UNLOCK_TURN) | (other["unlocked"][..., 0] > 0.5)  # 手柄转够或已解锁
        opened = other["door_q"][..., 0] >= DOOR_OPEN_MIN  # 门开度达标
        return unlocked & opened  # 解锁且开门达标即成功
