"""Single-arm push baseline environment.

The robot must push a cube across the table into a goal region without lifting
it off the surface.
"""
# 模块文档字符串：单臂推箱基线环境，机器人需在不离开桌面的情况下把立方体推入目标区域

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器，将环境登记到全局注册表
from dexsuite.environments.base_env import BaseEnv  # 基础环境基类
from dexsuite.utils.randomizers import sample_in_aabb_center_xy_band  # 在 AABB 中心 xy 带内采样位置的随机化工具

# Simulation
# 仿真参数配置
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 物理子步数
HORIZON = 200  # At 20hz this is 10 seconds（回合最大步数，20Hz 下为 10 秒）

# Task
# 任务相关常量
CUBE_SIZE = 0.05  # 立方体边长（米）
GOAL_R = 0.02  # 目标标记球半径（米）

# Sampling
# 采样参数
BAND_XY = 0.10  # 立方体采样带宽度（米）
GOAL_Y_OFFSET = -0.20  # 目标相对立方体生成点的 y 向偏移（米）

# Success / failure
# 成功 / 失败判定参数
SUCCESS_THR = 0.03  # 成功距离阈值（米）
LIFT_THR = 0.03  # 抬离判定阈值（米）


@register_env("push")  # 将该环境以名字 "push" 注册到全局环境注册表
class PushEnv(BaseEnv):  # 单臂推箱环境类，继承 BaseEnv
    """Push a cube to a nearby goal marker."""  # 类文档字符串：把立方体推到附近的目标标记

    def __init__(  # 构造函数
        self,
        *,
        robot=None,  # 机器人配置
        cameras=None,  # 相机配置
        sim=None,  # 仿真配置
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

    def _setup_scene(self) -> None:  # 场景搭建钩子：创建任务实体
        """Create task entities (cube + goal marker)."""  # 方法文档字符串：创建任务实体（立方体 + 目标标记）
        self.cube = self.scene.add_entity(  # 添加立方体实体并保存引用
            gs.morphs.Box(size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),  # 使用边长 CUBE_SIZE 的立方体几何
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self.goal = self.scene.add_entity(  # 添加目标标记球实体并保存引用
            gs.morphs.Sphere(radius=GOAL_R, fixed=True, collision=False),  # 半径 GOAL_R 的球体，固定且无碰撞
            surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0)),  # 表面颜色（红色）
        )

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子：重置立方体与目标位置
        """Reset cube and goal poses.

        The goal is placed at a fixed offset from the cube spawn and then
        clamped to the workspace AABB.

        Args:
            envs_idx: Optional subset of environments to reset (batched sim).
        """
        # 方法文档字符串：重置立方体与目标位姿；目标置于立方体生成点固定偏移处并夹到工作空间 AABB 内
        cube_pos = sample_in_aabb_center_xy_band(  # 在 AABB 中心 xy 带内采样立方体位置
            self.world_aabb,  # 工作空间包围盒
            band_xy=BAND_XY,  # 采样带宽度
            z=CUBE_SIZE * 0.5,  # 立方体中心高度（半高）
            env_idx=envs_idx,  # 指定要采样的环境子集
        )
        self.cube.set_pos(cube_pos, envs_idx=envs_idx)  # 设置立方体位置

        # Legacy quirk: Allegro's teleop/config pipeline is mirrored relative
        # to Robotiq/UMI for this task, so flip the goal offset sign only for
        # that embodiment.
        # 历史遗留：Allegro 的遥操作/配置管线相对 Robotiq/UMI 镜像，因此仅对该构型翻转目标偏移符号
        goal_y_offset = GOAL_Y_OFFSET  # 默认 y 向偏移
        if getattr(self.robot_options.single, "gripper", None) == "allegro":  # 若夹爪类型为 allegro
            goal_y_offset = -GOAL_Y_OFFSET  # 翻转偏移符号

        # Goal is cube shifted -0.20 m in Y, clamped to the workspace.
        # 目标为立方体沿 Y 偏移 -0.20 米处，并夹到工作空间内
        self.goal.set_pos(  # 设置目标标记球位置
            self.world_aabb.clamp(  # 将目标位置夹到工作空间 AABB 内
                cube_pos + torch.tensor([0.0, goal_y_offset, 0.0], device=self.device),  # 立方体位置加 y 偏移
            ),
            envs_idx=envs_idx,  # 指定要设置的环境子集
        )

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 提供额外观测
        """Expose cube and goal poses in obs['state']['other']."""  # 方法文档字符串：将立方体与目标位姿暴露到 obs['state']['other']
        return {  # 返回额外观测字典
            "cube_pos": self.cube.get_pos(),  # 立方体位置
            "cube_quat": self.cube.get_quat(),  # 立方体姿态四元数
            "goal_pos": self.goal.get_pos(),  # 目标位置
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定
        """Check success based on cube-to-goal distance."""  # 方法文档字符串：根据立方体到目标的距离判定成功
        cube_position = obs["state"]["other"]["cube_pos"].reshape(-1, 3)  # 立方体位置展平为 (B, 3)
        goal_position = obs["state"]["other"]["goal_pos"].reshape(-1, 3)  # 目标位置展平为 (B, 3)
        distance_to_goal = torch.norm(cube_position - goal_position, dim=-1)  # 立方体到目标的欧氏距离
        return distance_to_goal < SUCCESS_THR  # 距离小于成功阈值视为成功

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定
        """Fail if TCP leaves workspace or cube is lifted off the table."""  # 方法文档字符串：TCP 出界或立方体被抬离桌面即失败
        is_tcp_outside_workspace = self._is_tcp_outside_workspace(obs)  # TCP 是否在工作空间外
        cube_position = obs["state"]["other"]["cube_pos"].reshape(-1, 3)  # 立方体位置展平为 (B, 3)
        cube_z = cube_position[:, 2]  # 取立方体 z 坐标
        is_cube_lifted = cube_z > (CUBE_SIZE * 0.5 + LIFT_THR)  # z 高于桌面 + 阈值则视为被抬离
        return is_tcp_outside_workspace | is_cube_lifted  # 任一条件成立即失败
