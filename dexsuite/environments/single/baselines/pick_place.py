"""Single-arm pick-and-place baseline environment.

The robot must pick a cube and place it near a fixed goal marker in the
workspace.
"""
# 模块文档字符串：单臂抓取-放置基线环境，机器人需抓起一个立方体并放到工作空间内固定目标标记附近

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器，将环境登记到全局注册表
from dexsuite.environments.base_env import BaseEnv  # 基础环境基类
from dexsuite.utils.randomizers import (  # 随机化采样工具
    sample_in_aabb_center_xy_band,  # 在 AABB 中心 xy 带内采样位置
)

# Simulation
# 仿真参数配置
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 物理子步数
HORIZON = 200  # At 20hz this is 10 seconds（回合最大步数，20Hz 下为 10 秒）

# Task
# 任务相关常量
CUBE_SIZE = 0.05  # 立方体边长（米）
GOAL_R = 0.02  # 目标标记球半径（米）
GOAL_Z = 0.01  # 目标标记球中心高度（米）

# Sampling
# 采样参数
GOAL_BAND = 0.05  # 目标采样带宽度（米）
CUBE_BAND = 0.05  # 5 cm radius band around the AABB center for the cube（立方体在 AABB 中心周围 5 厘米半径带内采样）

# Success
# 成功判定参数
SUCCESS_THR = 0.03  # 成功距离阈值（米）


@register_env("pick_place")  # 将该环境以名字 "pick_place" 注册到全局环境注册表
class PickPlaceEnv(BaseEnv):  # 单臂抓取-放置环境类，继承 BaseEnv
    """Pick a cube and place it at a goal location."""  # 类文档字符串：抓取立方体并放置到目标位置

    def __init__(  # 构造函数
        self,
        *,
        robot,  # 机器人配置
        cameras,  # 相机配置
        sim,  # 仿真配置
        render_mode: str | None = None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kw,  # 透传给底层 genesis.Scene 的额外关键字参数
    ):
        """Initialize the environment.

        Args:
            robot: Robot options.
            cameras: Camera options.
            sim: Simulation options.
            render_mode: Rendering mode. Use "human" to open the viewer.
            seed: Optional random seed.
            scene_kw: Additional keyword arguments forwarded to the underlying genesis.Scene.
        """
        # 方法文档字符串：初始化环境；各参数含义见 Args 说明
        super().__init__(  # 调用父类 BaseEnv 构造函数
            robot_options=robot,  # 传入机器人配置
            cameras_options=cameras,  # 传入相机配置
            sim_options=sim,  # 传入仿真配置
            render_mode=render_mode,  # 传入渲染模式
            seed=seed,  # 传入随机种子
            sim_dt=SIM_DT,  # 传入仿真时间步长
            substeps=SUBSTEPS,  # 传入子步数
            horizon=HORIZON,  # 传入回合最大步数
            **scene_kw,  # 透传额外场景参数
        )

    def _setup_scene(self) -> None:  # 场景搭建钩子：创建任务实体并预计算采样辅助量
        """Create task entities and precompute sampling helpers."""  # 方法文档字符串：创建任务实体并预计算采样辅助量
        self.cube = self.scene.add_entity(  # 添加立方体实体并保存引用
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 使用边长 CUBE_SIZE 的立方体几何
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self.goal = self.scene.add_entity(  # 添加目标标记球实体并保存引用
            gs.morphs.Sphere(radius=GOAL_R, fixed=True, collision=False),  # 半径 GOAL_R 的球体，固定且无碰撞
            surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0)),  # 表面颜色（红色）
        )

        # Top-right quadrant of the workspace (pos X & pos Y halves)
        # 取工作空间的右上象限（X 正半轴与 Y 正半轴）
        goal_quadrant_aabb = self.world_aabb.half(axis="x", side="right").half(  # 先取 x 轴右半，再取 y 轴高半
            axis="y",  # 沿 y 轴继续切分
            side="high",  # 取高（正）侧
        )
        goal_quadrant_center_xyz = goal_quadrant_aabb.center()  # (3,)（象限包围盒中心坐标 (3,)）

        goal_center_xy = torch.stack(  # 用象限中心的 x、y 堆叠成二维坐标
            (goal_quadrant_center_xyz[0], goal_quadrant_center_xyz[1]),  # 取中心 x 和 y
            dim=0,  # 沿第 0 维堆叠
        ).to(self.device)  # 移到计算设备
        goal_z_tensor = torch.tensor(GOAL_Z, device=self.device, dtype=torch.float32)  # 目标 z 坐标张量
        self.goal_pos_fixed = torch.cat(  # 拼接出固定的目标位置 (3,)
            (goal_center_xy, goal_z_tensor.view(1)),  # xy 坐标与标量 z 拼接
            dim=0,  # 沿第 0 维拼接
        )  # (3,)（得到三维目标位置）
        self.cube_z = float(CUBE_SIZE * 0.5)  # 立方体半高（用于设定采样高度）

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子：重置立方体与目标位置
        """Reset cube and goal poses.

        Args:
            envs_idx: Optional subset of environments to reset (batched sim).
        """
        # 方法文档字符串：重置立方体与目标位姿；envs_idx 为待复位的环境子集
        # Cube: sample in a 5 cm radial band around the AABB center
        # 立方体：在 AABB 中心周围 5 厘米半径带内采样
        cube_pos = sample_in_aabb_center_xy_band(  # 在 AABB 中心 xy 带内采样立方体位置
            self.world_aabb,  # 工作空间包围盒
            band_xy=CUBE_BAND,  # 采样带宽度
            z=self.cube_z,  # 立方体中心高度（半高）
            env_idx=envs_idx,  # 指定要采样的环境子集
            mode="circle",  # 圆形带采样模式
        )

        # Place cube and fixed goal
        # 放置立方体与固定目标
        self.cube.set_pos(cube_pos, envs_idx=envs_idx)  # 设置立方体位置

        goal_quadrant_aabb = self.world_aabb.half(axis="x", side="right").half(  # 重新计算右上象限包围盒
            axis="y",  # 沿 y 轴切分
            side="high",  # 取高（正）侧
        )

        goal_position_sample = sample_in_aabb_center_xy_band(  # 在右上象限内采样目标位置
            goal_quadrant_aabb,  # 右上象限包围盒
            band_xy=GOAL_BAND,  # 采样带宽度
            z=GOAL_Z,  # 目标球心高度
            env_idx=envs_idx,  # 指定要采样的环境子集
            mode="circle",  # 圆形带采样模式
        )
        self.goal_pos_fixed = goal_position_sample  # 记录采样到的目标位置
        goal_pos = self.goal_pos_fixed  # 目标位置赋值给局部变量
        self.goal.set_pos(goal_pos, envs_idx=envs_idx)  # 设置目标标记球位置

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 提供额外观测
        """Expose cube and goal poses in obs['state']['other']."""  # 方法文档字符串：将立方体与目标位姿暴露到 obs['state']['other']
        return {  # 返回额外观测字典
            "cube_pos": self.cube.get_pos(),  # 立方体位置
            "cube_quat": self.cube.get_quat(),  # 立方体姿态四元数
            "goal_pos": self.goal.get_pos(),  # 目标位置
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定
        """Check success based on cube-to-goal distance."""  # 方法文档字符串：根据立方体到目标的距离判定成功
        cube_position = obs["state"]["other"]["cube_pos"]  # (3,) or (B,3)（立方体位置，(3,) 或 (B,3)）
        goal_position = obs["state"]["other"]["goal_pos"]  # (3,) or (B,3)（目标位置，(3,) 或 (B,3)）
        distance_to_goal = torch.linalg.norm(  # 计算立方体到目标的欧氏距离
            cube_position - goal_position,  # 位置差
            dim=-1,  # 沿最后一维求范数
        )  # scalar if 1D, (B,) if 2D（1D 时为标量，2D 时为 (B,)）
        return distance_to_goal < SUCCESS_THR  # 距离小于成功阈值视为成功

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定
        """Fail the episode if the TCP leaves the workspace."""  # 方法文档字符串：TCP 离开工作空间即失败
        return self._is_tcp_outside_workspace(obs)  # 复用基类的 TCP 出界判定
