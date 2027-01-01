"""Single-arm drill-to-point rigid environment.

The robot must align a power-drill tip with a target marker on a wooden wall.
"""
# 模块文档字符串：单臂钻头对点刚体环境。机器人需将电钻钻头尖端对准木墙上目标标记

from __future__ import annotations  # 启用延迟注解求值

import math  # 数学函数库（弧度换算等）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资产文件路径
from dexsuite.utils.orientation_utils import quat_to_rpy_wxyz_torch  # 四元数转滚转/俯仰/偏航角
from dexsuite.utils.randomizers import (  # 随机采样工具
    YawRandomizer,  # 偏航随机器
    sample_in_aabb_center_xyz_band,  # 在 AABB 内按中心带采样 XYZ
)
from dexsuite.utils.robot_utils import link_entities  # 将子实体刚性连接到父实体连杆

SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 每步子步数
HORIZON = 300  # 回合最大步数

DRILL_BASE_QUAT = (0.0, 0.0, 0.7071068, 0.7071068)  # 钻头基础姿态（wxyz 四元数）

WALL_BASE_POS = (0.55, 0.55, 0.35)  # 木墙基础位置
WALL_EULER_DEG = (0.0, 0.0, 80.0)  # 木墙欧拉角（度）
WALL_SCALE = 0.5  # 木墙缩放比例

WALL_BAND_XYZ = (0.05, 0.0, 0.05)  # 木墙采样带宽（x/y/z，米）
SLOPE_TILT = -35.0  # 墙面倾斜坡度角（度）


DRILL_TIP_LOCAL = (-0.12, 0.055, 0.00)  # 钻头尖端局部位置
TARGET_LOCAL_POS = (-0.02, 0.005, 0.00)  # 目标标记局部位置


DRILL_YAW_DEG = 10.0  # 钻头偏航随机范围（度）


TIP_TARGET_DIST_THR = 0.03  # 钻尖到目标距离成功阈值（米）

PITCH_TARGET_RAD = 0.0  # 目标俯仰角（弧度）
PITCH_TOL_RAD = math.radians(20.0)  # 俯仰角容差（弧度）
YAW_TARGET_RAD = 1.39  # 目标偏航角（弧度）
YAW_TOL_RAD = math.radians(20.0)  # 偏航角容差（弧度）


@register_env("drill_to_point")  # 注册名为 drill_to_point 的环境
class DrillToPointEnv(BaseEnv):  # 钻头对点环境类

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
        drill_path = get_object_path("tools/power_drill")  # 获取电钻资产路径
        wood_block = get_object_path("tools/wood_block/wood_block_fixed.xml")  # 获取木块资产路径

        self.robot_offset_box = self.world_aabb.half("x", "low")  # 取工作空间 x 低半区作为机器人偏移盒

        self.wood_box = self.world_aabb.half("y", "high")  # 取工作空间 y 高半区作为木墙采样盒
        self.wood_box.min[0] = self.robot_offset_box.max[0]  # 木墙盒 x 下界对齐机器人盒上界

        self.drill_box = self.world_aabb.half("y", "low")  # 取工作空间 y 低半区作为钻头采样盒
        self.drill_box.min[0] = self.robot_offset_box.max[0]  # 钻头盒 x 下界对齐机器人盒上界
        drill_spawn_center_xyz = self.drill_box.center()  # 钻头采样盒中心
        drill_spawn_pos_list = drill_spawn_center_xyz.tolist()  # 中心转列表
        drill_spawn_pos_list[2] = 0.1  # 将 z 高度设为 0.1 米
        self.drill_spawn_pos = tuple(drill_spawn_pos_list)  # 保存钻头生成位置（元组）
        self.drill_yaw_half_range_rad = math.radians(DRILL_YAW_DEG)  # 钻头偏航半范围（弧度）

        self.drill = self.scene.add_entity(  # 添加电钻实体
            gs.morphs.MJCF(  # 用 MJCF 描述电钻
                file=str(drill_path),  # 电钻资产文件
                quat=DRILL_BASE_QUAT,  # 基础姿态
                collision=True,  # 开启碰撞
                pos=self.drill_spawn_pos,  # 生成位置
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        self.drill_tip = self.scene.add_entity(  # 添加钻尖标记球实体
            gs.morphs.Sphere(  # 用球体描述钻尖
                radius=0.01,  # 半径 0.01 米
                collision=False,  # 无碰撞
                fixed=True,  # 固定
                pos=DRILL_TIP_LOCAL,  # 局部位置
                euler=(90,0,180),       # 旋转使轴与世界坐标系一致
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.2, 0.8, 0.2)),  # 绿色表面
        )
        link_entities(  # 将钻尖刚性连接到电钻
            parent_entity=self.drill,  # 父实体为电钻
            child_entity=self.drill_tip,  # 子实体为钻尖
            parent_link_name=self.drill.links[0].name,  # 父连杆名（电钻首个连杆）
            child_link_name=self.drill_tip.links[0].name,  # 子连杆名（钻尖首个连杆）
        )

        self.wooden_wall = self.scene.add_entity(  # 添加木墙实体
            gs.morphs.MJCF(  # 用 MJCF 描述木墙
                batch_fixed_verts=True,  # 批量复位时按环境更新固定体位姿
                file=str(wood_block),  # 木墙资产文件
                pos=WALL_BASE_POS,  # 基础位置
                euler=WALL_EULER_DEG,  # 欧拉角
                scale=WALL_SCALE,  # 缩放
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )

        self.target = self.scene.add_entity(  # 添加目标标记实体
            gs.morphs.Cylinder(  # 用圆柱体描述目标标记
                height=0.01,  # 高度 0.01 米
                radius=0.005,  # 半径 0.005 米
                pos=TARGET_LOCAL_POS,  # 局部位置
                # euler=TARGET_EULER_DEG,  # （注释掉的欧拉角）
                fixed=True,  # 固定
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Default(color=(0.2, 0.8, 0.2)),  # 绿色表面
        )
        link_entities(  # 将目标标记刚性连接到木墙
            parent_entity=self.wooden_wall,  # 父实体为木墙
            child_entity=self.target,  # 子实体为目标标记
            parent_link_name=self.wooden_wall.links[0].name,  # 父连杆名（木墙首个连杆）
            child_link_name=self.target.links[0].name,  # 子连杆名（目标首个连杆）
        )

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子
        self._drops = 0  # 初始化掉落计数
        # Randomize drill yaw around base orientation (absolute, world-frame)
        # 注释：围绕基础姿态随机化钻头偏航（绝对世界坐标系）

        yaw_rand_quat = YawRandomizer( yaw_range=(-self.drill_yaw_half_range_rad, self.drill_yaw_half_range_rad)).quat(  # 生成偏航随机四元数
            base_quat=DRILL_BASE_QUAT, frame="world",env_idx = envs_idx  # 以基础姿态为基准、世界坐标系
        )

        self.drill.set_quat(yaw_rand_quat, envs_idx=envs_idx)  # 设置钻头随机姿态

        slope_tilt_rad = math.radians(SLOPE_TILT)  # 坡度角转弧度
        wall_slope = float(math.tan(slope_tilt_rad))  # 计算坡面斜率（tan）
        wall_intercept = float(WALL_BASE_POS[1]) - wall_slope * float(WALL_BASE_POS[0])  # 计算坡面直线截距

        wall_position_sample = sample_in_aabb_center_xyz_band(  # 在木墙盒内采样位置
            self.wood_box,  # 采样盒
            band_xyz=WALL_BAND_XYZ,  # 带宽
            range_z=(0.48, 0.58),  # z 范围
            env_idx=envs_idx,  # 环境索引
        )
        is_single_env_sample = wall_position_sample.ndim == 1  # 判断是否为单环境采样（一维）
        wall_positions = wall_position_sample.reshape(-1, 3).to(  # 整形为 (-1,3) 并转换
            device=self.device,  # 放到计算设备
            dtype=torch.float32,  # 转浮点 32
        )

        wall_x = wall_positions[:, 0]  # 提取 x 坐标
        wall_y_on_line = wall_slope * wall_x + float(wall_intercept)  # 按坡度直线计算 y
        wall_y = wall_y_on_line.clamp(  # 将 y 限制在盒内
            float(self.wood_box.min[1]),  # 盒 y 下界
            float(self.wood_box.max[1]),  # 盒 y 上界
        )
        wall_z = wall_positions[:, 2]  # 提取 z 坐标

        clamped_wall_positions = torch.stack([wall_x, wall_y, wall_z], dim=1)  # 组合 x/y/z 为位置张量
        clamped_wall_positions = self.wood_box.clamp(clamped_wall_positions)  # 再次钳制到盒内
        wall_positions_to_set = (  # 选择最终要设置的位置
            clamped_wall_positions.squeeze(0)  # 单环境则去掉批次维
            if is_single_env_sample  # 条件：单环境采样
            else clamped_wall_positions  # 多环境保持原样
        )

        self.wooden_wall.set_pos(wall_positions_to_set, envs_idx=envs_idx)  # 设置木墙位置

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测钩子
        """Expose task-relevant rigid-body poses under obs['state']['other'].

        Returns:
            A dictionary of tensors:
            - drill_pos, drill_quat
            - drill_tip_pos, drill_tip_quat
            - target_pos, target_quat
        """
        # 方法文档字符串：在 obs['state']['other'] 下暴露任务相关的刚体位姿，返回钻头、钻尖、目标的位置与姿态字典
        return {  # 返回额外观测字典
            "drill_pos": self.drill.get_pos(),  # 钻头位置
            "drill_quat": self.drill.get_quat(),  # 钻头姿态
            "drill_tip_pos": self.drill_tip.get_pos(),  # 钻尖位置
            "drill_tip_quat": self.drill_tip.get_quat(),  # 钻尖姿态
            "target_pos": self.target.get_pos(),  # 目标位置
            "target_quat": self.target.get_quat(),  # 目标姿态
        }


    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        drill_tip_pos = obs["state"]["other"]["drill_tip_pos"].reshape(-1, 3)  # 钻尖位置整形为 (-1,3)
        target_pos = obs["state"]["other"]["target_pos"].reshape(-1, 3)  # 目标位置整形为 (-1,3)
        dist = torch.linalg.norm(drill_tip_pos - target_pos, dim=-1)  # 计算钻尖到目标距离

        dist_ok = dist <= TIP_TARGET_DIST_THR  # 距离是否达标

        drill_quat = obs["state"]["other"]["drill_tip_quat"].reshape(-1, 4)  # 钻尖姿态整形为 (-1,4)
        rpy = quat_to_rpy_wxyz_torch(drill_quat)  # 四元数转欧拉角

        pitch = rpy[:, 1]  # 提取俯仰角
        yaw = rpy[:, 2]  # 提取偏航角

        pitch_err = torch.abs(  # 计算俯仰角误差（取绝对环绕角差）
            torch.atan2(  # atan2 求环绕角差
                torch.sin(pitch - PITCH_TARGET_RAD),  # 正弦分量
                torch.cos(pitch - PITCH_TARGET_RAD),  # 余弦分量
            ),
        )

        yaw_err = torch.abs(  # 计算偏航角误差（取绝对环绕角差）
            torch.atan2(  # atan2 求环绕角差
                torch.sin(yaw - YAW_TARGET_RAD),  # 正弦分量
                torch.cos(yaw - YAW_TARGET_RAD),  # 余弦分量
            ),
        )

        pitch_ok = pitch_err <= PITCH_TOL_RAD  # 俯仰角是否达标
        yaw_ok = yaw_err <= YAW_TOL_RAD  # 偏航角是否达标

        return dist_ok & pitch_ok & yaw_ok  # 距离、俯仰、偏航均达标即成功
