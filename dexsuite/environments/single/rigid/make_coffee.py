"""Single-arm make-coffee rigid environment.

The robot must place a mug onto the tray region of a fixed coffee machine. The
target marker is attached to the machine to represent the tray goal pose.
"""
# 模块文档字符串：单臂冲咖啡刚体环境。机器人需将杯子放到固定咖啡机的托盘区域，目标标记附着于机器上表示托盘目标位姿

from __future__ import annotations  # 启用延迟注解求值

import math  # 数学函数库（弧度换算等）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资产文件路径
from dexsuite.utils.orientation_utils import quat_to_rpy_wxyz_torch  # 四元数转欧拉角
from dexsuite.utils.randomizers import (  # 随机采样工具
    YawRandomizer,  # 偏航随机器
    sample_in_aabb_center_xyz_band,  # 在 AABB 内按中心带采样 XYZ
)
from dexsuite.utils.robot_utils import link_entities  # 将子实体刚性连接到父实体连杆

SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 每步子步数
HORIZON = 300  # 回合最大步数


MACHINE_SCALE = 0.25  # 咖啡机缩放比例
MUG_SCALE = 1.0  # 杯子缩放比例

MACHINE_Z = 0.1275  # 咖啡机采样高度（米）
MUG_Z_OFFSET = 0.05  # 杯子采样高度偏移（米）
MACHINE_XY_BAND = 0.1  # 咖啡机采样带宽（米）
MACHINE_OFFSET_X = 0.5  # 咖啡机 x 偏移（米，未直接使用）
MACHINE_OFFSET_Y = 0.2  # 咖啡机 y 偏移（米，未直接使用）
MACHINE_PUSH_XY = 0.1  # 咖啡机位置沿 x/y 额外推进量（米）

MUG_XY_BAND = 0.3  # 杯子采样带宽（米）
YAW_DEG = 45.0  # 最大偏航角（度）

MUG_TARGET_LOCAL = (-0.175, 0.0, -0.05)  # 杯子目标标记局部位置


SUCCESS_THR_XY = 0.06  # 成功判定水平距离阈值（米）
SUCCESS_THR_YAW_RAD = 1.1  # 成功判定偏航角阈值（弧度）


@register_env("make_coffee")  # 注册名为 make_coffee 的环境
class MakeCoffeeEnv(BaseEnv):  # 冲咖啡环境类
    """Place a mug on the tray of a coffee machine."""
    # 类文档字符串：将杯子放到咖啡机托盘上
    def __init__(  # 构造函数
        self,
        *,
        robot,  # 机器人配置
        cameras,  # 相机配置
        sim,  # 仿真配置
        render_mode: str | None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kw,  # 透传额外场景参数
    ):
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
        machine_path = get_object_path("partnet/nespresso_machine")  # 获取咖啡机资产路径
        mug_path = get_object_path("kitchen/mug")  # 获取杯子资产路径

        self.machine = self.scene.add_entity(  # 添加咖啡机实体
            morph=gs.morphs.URDF(  # 用 URDF 描述咖啡机
                file=str(machine_path),  # 咖啡机资产文件
                scale=MACHINE_SCALE,  # 缩放
                fixed=True,  # 固定
                batch_fixed_verts=True,  # 批量复位时按环境更新固定体位姿
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        self.mug = self.scene.add_entity(  # 添加杯子实体
            morph=gs.morphs.MJCF(  # 用 MJCF 描述杯子
                file=str(mug_path),  # 杯子资产文件
                scale=MUG_SCALE,  # 缩放
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        self.mug_target = self.scene.add_entity(  # 添加杯子目标标记实体
            morph=gs.morphs.Sphere(  # 用球体描述目标标记
                radius=0.01,  # 半径 0.01 米
                collision=False,  # 无碰撞
                fixed=True,  # 固定
                pos=MUG_TARGET_LOCAL,  # 局部位置
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(255, 0.0, 0.0)),  # 红色表面
        )
        link_entities(  # 将目标标记刚性连接到咖啡机
            parent_entity=self.machine,  # 父实体为咖啡机
            child_entity=self.mug_target,  # 子实体为目标标记
            parent_link_name=self.machine.links[0].name,  # 父连杆名（咖啡机首个连杆）
            child_link_name=self.mug_target.links[0].name,  # 子连杆名（目标首个连杆）
        )

        self.machine_box = self.world_aabb.half("y", "high")  # 取工作空间 y 高半区作为咖啡机采样盒
        self.mug_box = self.world_aabb.half("y", "low")  # 取工作空间 y 低半区作为杯子采样盒


    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子
        self._resting = 0  # 初始化静止计数
        self._drops = 0  # 初始化掉落计数

        mug_pos = sample_in_aabb_center_xyz_band(  # 采样杯子位置
            self.mug_box,  # 杯子采样盒
            band_xyz=(MUG_XY_BAND, MUG_XY_BAND, 0),  # x/y 带宽，z 固定
            range_z=(MUG_Z_OFFSET, MUG_Z_OFFSET),  # z 固定高度
            env_idx=envs_idx,  # 环境索引
        )

        machine_pos = sample_in_aabb_center_xyz_band(  # 采样咖啡机位置
            self.machine_box,  # 咖啡机采样盒
            range_x=(  # x 范围（靠近盒上界）
                float(self.machine_box.max[0]) - MACHINE_XY_BAND,  # x 下界
                float(self.machine_box.max[0]),  # x 上界
            ),
            range_y=(  # y 范围（靠近盒上界）
                float(self.machine_box.max[1]) - MACHINE_XY_BAND,  # y 下界
                float(self.machine_box.max[1]),  # y 上界
            ),
            range_z=(MACHINE_Z, MACHINE_Z),  # z 固定高度
            env_idx=envs_idx,  # 环境索引
        )
        machine_pos = machine_pos.reshape(-1, 3)  # 整形为 (-1,3)
        machine_pos[:, 0] += MACHINE_PUSH_XY  # x 方向推进
        machine_pos[:, 1] += MACHINE_PUSH_XY  # y 方向推进
        machine_pos = self.machine_box.clamp(machine_pos)  # 钳制到盒内
        if machine_pos.shape[0] == 1 and envs_idx is None:  # 单环境且未指定索引
            machine_pos = machine_pos.squeeze(0)  # 去掉批次维

        yaw_limit_rad = math.radians(YAW_DEG)  # 最大偏航角转弧度
        yaw_randomizer = YawRandomizer(yaw_range=(yaw_limit_rad / 3, yaw_limit_rad))  # 偏航随机范围（1/3 到满）
        machine_quat = yaw_randomizer.quat(env_idx=envs_idx,)  # 生成咖啡机随机姿态

        self.machine.set_pos(machine_pos, envs_idx=envs_idx)  # 设置咖啡机位置
        self.machine.set_quat(machine_quat, envs_idx=envs_idx)  # 设置咖啡机姿态

        self.mug.set_pos(mug_pos, envs_idx=envs_idx)  # 设置杯子位置
        self.mug.set_quat(yaw_randomizer.quat(env_idx=envs_idx,), envs_idx=envs_idx)  # 设置杯子随机姿态

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测钩子
        return {  # 返回额外观测字典
            "machine_pos": self.machine.get_pos(),  # 咖啡机位置
            "machine_quat": self.machine.get_quat(),  # 咖啡机姿态
            "mug_pos": self.mug.get_pos(),  # 杯子位置
            "mug_quat": self.mug.get_quat(),  # 杯子姿态
            "mug_target_pos": self.mug_target.get_pos(),  # 目标标记位置
            "mug_target_quat": self.mug_target.get_quat(),  # 目标标记姿态
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        mug_position = obs["state"]["other"]["mug_pos"]  # 杯子位置
        mug_target_position = obs["state"]["other"]["mug_target_pos"]  # 目标位置
        mug_to_target_offset = mug_position - mug_target_position  # 杯子到目标的偏移
        mug_to_target_distance = torch.norm(mug_to_target_offset, dim=-1)  # 杯子到目标的距离

        within_xy = mug_to_target_distance < SUCCESS_THR_XY  # 水平距离是否达标

        mug_yaw = quat_to_rpy_wxyz_torch(obs["state"]["other"]["mug_quat"])[..., 2]  # 杯子偏航角
        target_yaw = quat_to_rpy_wxyz_torch(  # 目标标记偏航角
            obs["state"]["other"]["mug_target_quat"],  # 目标标记姿态
        )[..., 2]  # 取偏航角
        yaw_delta = torch.atan2(  # 计算环绕偏航角差
            torch.sin(mug_yaw - target_yaw),  # 正弦分量
            torch.cos(mug_yaw - target_yaw),  # 余弦分量
        )
        yaw_misaligned_enough = torch.abs(yaw_delta) > SUCCESS_THR_YAW_RAD  # 偏航差是否超过阈值（此处判"未对齐"）

        return within_xy & yaw_misaligned_enough  # 位置达标且角度差够大即成功
