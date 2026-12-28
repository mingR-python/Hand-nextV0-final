"""Single-arm lift baseline environment.

The robot must lift a rigid cube from the table to a fixed goal marker above
its spawn position.
"""
# 模块文档字符串：单臂举升基线环境，机器人需把桌面上一个刚体立方体举升到其生成位置上方的固定目标标记处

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
HORIZON = 600  # 回合最大步数

# Task
# 任务相关常量
CUBE_SIZE = 0.05  # 立方体边长（米）
GOAL_R = 0.02  # 目标标记球半径（米）
GOAL_UP = 0.20 + CUBE_SIZE / 2.0  # 目标球心高度 = 立方体中心上方 0.20 米（米）
LIFT_EPS = 0.01  # 高度判定容差（米）

# Reward shaping
# 奖励塑形参数
CENTER_BAND = 0.25  # 中心采样带宽度（米）
TCP_THR = 0.05  # TCP 接近阈值（米）
STD = 0.3  # 距离标准化尺度

REACH_STD = 0.30  # 到达项粗粒度标准差（米）
REACH_FINE_STD = 0.08  # 到达项细粒度标准差（米）
GOAL_STD = 0.30  # 目标项粗粒度标准差（米）
GOAL_FINE_STD = 0.05  # 目标项细粒度标准差（米）
GRASP_HEIGHT_OFFSET = 0.018  # 抓取点相对立方体中心的高度偏移（米）
MIN_LIFT_HEIGHT = 0.04  # 判定"已举升"的最小高度（米）

REACH_W = 0.25  # 到达项权重
REACH_FINE_W = 2.0  # 细粒度到达项权重
LIFTED_W = 15.0  # 举升成功项权重
GOAL_TRACKING_W = 16.0  # 目标追踪项权重
GOAL_TRACKING_FINE_W = 5.0  # 细粒度目标追踪项权重
NEAR_CLOSE_W = 2.0  # 近距闭合项权重

ACT_RATE_W = -1.0e-4  # Isaac Lab-style action_rate penalty on ||a - a_prev||^2（动作变化率的惩罚权重）
JOINT_VEL_W = -1.0e-4  # joint_vel penalty on ||qdot||^2（关节速度的惩罚权重）
SUCCESS_THRESHOLD = 0.03  # 3 cm success, like your docstring（成功判定阈值，3 厘米）
TIME_PENALTY = 2.0e-3  # 每步时间惩罚（鼓励尽快完成）


def _as_feature_batch(value: torch.Tensor) -> torch.Tensor:  # 把任意张量统一为 (B, F) 特征批次形状
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)  # 非张量则转为张量
    if tensor.ndim == 0:  # 标量（0 维）
        return tensor.reshape(1, 1)  # 转为 (1, 1)
    if tensor.ndim == 1:  # 一维向量
        return tensor.unsqueeze(0)  # 转为 (1, F)
    return tensor.reshape(-1, tensor.shape[-1])  # 高维则展平为 (B, F)


@register_env("lift")  # 将该环境以名字 "lift" 注册到全局环境注册表
class LiftEnv(BaseEnv):  # 单臂举升环境类，继承 BaseEnv
    """Lift a cube to a target height above its spawn."""  # 类文档字符串：把立方体举升到其生成位置上方的目标高度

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
            surface=gs.surfaces.Default(color=(0.90, 0.76, 0.16)),  # 表面颜色（黄色）
        )
        self.goal = self.scene.add_entity(  # 添加目标标记球实体并保存引用
            gs.morphs.Sphere(radius=GOAL_R, fixed=True, collision=False),  # 半径 GOAL_R 的球体，固定且无碰撞
            surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0)),  # 表面颜色（红色）
        )

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子：重置立方体与目标位置
        """Reset cube pose and place the goal above the cube.

        Args:
            envs_idx: Optional subset of environments to reset (batched sim).
        """
        # 方法文档字符串：重置立方体位姿并将目标放到立方体上方；envs_idx 为待复位的环境子集
        # cube at table level
        # 立方体放置在桌面高度
        cube_pos = sample_in_aabb_center_xy_band(  # 在工作空间 AABB 中心 xy 带内采样立方体位置
            self.world_aabb,  # 工作空间包围盒
            band_xy=(0.1, 0.25),  # 采样带（内半径 0.1，外半径 0.25）
            z=CUBE_SIZE / 2.0,  # 立方体中心高度（半高，使底面贴桌面）
            env_idx=envs_idx,  # 指定要采样的环境子集
            mode="square",  # 方形带采样模式
        )
        self.cube.set_pos(cube_pos, envs_idx=envs_idx)  # 设置立方体位置
        goal_pos = cube_pos + torch.as_tensor(  # 目标位置 = 立方体位置上方 GOAL_UP 处
            [0.0, 0.0, GOAL_UP],  # x、y 不变，z 偏移 GOAL_UP
            device=cube_pos.device,  # 与 cube_pos 同设备
            dtype=cube_pos.dtype,  # 与 cube_pos 同类型
        )
        self.goal.set_pos(goal_pos, envs_idx=envs_idx)  # 设置目标标记球位置

    def _compute_reward(self, obs: dict) -> torch.Tensor:  # 计算稠密奖励
        """Compute an Isaac Lab-style dense lift reward.

        Args:
            obs: Observation dict produced by BaseEnv.step.

        Returns:
            Reward tensor of shape (n_envs,).
        """
        # 方法文档字符串：计算 Isaac Lab 风格的稠密举升奖励，返回形状 (n_envs,) 的奖励张量
        terms = self._lift_reward_terms(obs)  # 计算各项奖励项

        action = _as_feature_batch(obs["state"]["other"]["action"])  # 当前动作转特征批次
        last_action = _as_feature_batch(obs["state"]["other"]["last_action"])  # 上一动作转特征批次
        action_rate = torch.sum((action - last_action) ** 2, dim=-1)  # 动作变化率 = 相邻动作差的平方和
        joint_velocity = _as_feature_batch(obs["state"]["manipulator"]["qvel"])  # 关节速度转特征批次

        reward = REACH_W * terms["reach_score"]  # 奖励 = 到达项权重 * 到达得分
        reward += REACH_FINE_W * terms["reach_fine_score"]  # 累加细粒度到达项
        reward += LIFTED_W * terms["lifted_score"]  # 累加举升成功项
        reward += GOAL_TRACKING_W * terms["goal_score"]  # 累加目标追踪项
        reward += GOAL_TRACKING_FINE_W * terms["goal_fine_score"]  # 累加细粒度目标追踪项
        reward += NEAR_CLOSE_W * terms["near_close_score"]  # 累加近距闭合项
        reward += JOINT_VEL_W * torch.sum(joint_velocity**2, dim=-1)  # 累加关节速度惩罚
        reward += ACT_RATE_W * action_rate  # 累加动作变化率惩罚
        reward -= TIME_PENALTY  # 减去每步时间惩罚
        return reward  # 返回总奖励

    def _lift_reward_terms(self, obs: dict) -> dict[str, torch.Tensor]:  # 计算各奖励塑形项
        """Return shaped reward terms for diagnostics and reward computation."""  # 方法文档字符串：返回用于诊断和奖励计算的塑形项
        tcp_position = _as_feature_batch(obs["state"]["gripper"]["tcp_pos"])  # 工具中心点位置转特征批次
        cube_position = _as_feature_batch(obs["state"]["other"]["cube_pos"])  # 立方体位置转特征批次
        target_position = _as_feature_batch(obs["state"]["other"]["target_pos"])  # 目标位置转特征批次

        grasp_position = cube_position.clone()  # 复制立方体位置作为抓取点基准
        grasp_position[..., 2] += GRASP_HEIGHT_OFFSET  # 抓取点在立方体上方偏移 GRASP_HEIGHT_OFFSET

        tcp_to_grasp = torch.linalg.norm(tcp_position - grasp_position, dim=-1)  # TCP 到抓取点的欧氏距离
        reach_score = 1.0 - torch.tanh(tcp_to_grasp / REACH_STD)  # 粗粒度到达得分（越近越接近 1）
        reach_fine_score = 1.0 - torch.tanh(tcp_to_grasp / REACH_FINE_STD)  # 细粒度到达得分

        target_height = torch.clamp(  # 计算目标举升高度（下界为立方体半高 + 小量）
            target_position[..., 2] - CUBE_SIZE / 2.0,  # 目标中心 z 减去半高
            min=CUBE_SIZE / 2.0 + 1e-6,  # 下限避免除零
        )
        height_score = torch.clamp(  # 高度得分 = 立方体实际举升高度 / 目标举升高度，截断到 [0,1]
            (cube_position[..., 2] - CUBE_SIZE / 2.0)  # 立方体中心 z 减去半高
            / torch.clamp(target_height - CUBE_SIZE / 2.0, min=1e-6),  # 除以目标举升高度
            min=0.0,  # 下限 0
            max=1.0,  # 上限 1
        )

        lifted_score = (cube_position[..., 2] > (CUBE_SIZE / 2.0 + MIN_LIFT_HEIGHT)).to(  # 立方体是否已举升到最小高度
            cube_position.dtype  # 布尔转与位置同类型的 0/1
        )
        cube_to_goal = torch.linalg.norm(cube_position - target_position, dim=-1)  # 立方体到目标的欧氏距离
        goal_score = lifted_score * (1.0 - torch.tanh(cube_to_goal / GOAL_STD))  # 粗粒度目标追踪得分（仅在举升后生效）
        goal_fine_score = lifted_score * (  # 细粒度目标追踪得分
            1.0 - torch.tanh(cube_to_goal / GOAL_FINE_STD)  # 用更小标准差使曲线更陡
        )

        action = _as_feature_batch(obs["state"]["other"]["action"])  # 当前动作转特征批次
        close_score = torch.zeros_like(reach_score)  # 闭合得分默认全 0
        if action.shape[-1] >= 9:  # 若动作维度至少 9（含手指关节）
            close_score = torch.clamp(  # 用第 8、7 号动作差值的一半估计手指闭合程度
                (action[..., 8] - action[..., 7]) * 0.5,  # 两指动作差
                min=0.0,  # 下限 0
                max=1.0,  # 上限 1
            )
        near_close_score = reach_fine_score * close_score  # 近距闭合得分 = 细粒度到达 * 闭合程度
        return {  # 返回各奖励项字典
            "reach_score": reach_score,  # 粗粒度到达得分
            "reach_fine_score": reach_fine_score,  # 细粒度到达得分
            "close_score": close_score,  # 闭合得分
            "near_close_score": near_close_score,  # 近距闭合得分
            "height_score": height_score,  # 高度得分
            "lifted_score": lifted_score,  # 举升成功标志
            "goal_score": goal_score,  # 粗粒度目标得分
            "goal_fine_score": goal_fine_score,  # 细粒度目标得分
            "tcp_to_grasp": tcp_to_grasp,  # TCP 到抓取点距离
            "cube_to_goal": cube_to_goal,  # 立方体到目标距离
        }

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 提供额外观测
        """Expose cube and goal poses in obs['state']['other']."""  # 方法文档字符串：将立方体与目标位姿暴露到 obs['state']['other']
        return {  # 返回额外观测字典
            "cube_pos": self.cube.get_pos(),  # 立方体位置
            "cube_quat": self.cube.get_quat(),  # 立方体姿态四元数
            "target_pos": self.goal.get_pos(),  # 目标位置
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定
        """Check success based on cube proximity to the target pose."""  # 方法文档字符串：根据立方体与目标位姿的接近程度判定成功
        cube_position = _as_feature_batch(obs["state"]["other"]["cube_pos"])  # 立方体位置转特征批次
        target_position = _as_feature_batch(obs["state"]["other"]["target_pos"])  # 目标位置转特征批次
        # Success if cube height reaches the target height (with tolerance).
        # 成功条件之一：立方体高度达到目标高度（带容差）
        target_z = GOAL_UP - LIFT_EPS  # 目标高度阈值 = 目标高度减去容差
        is_height_reached = cube_position[..., 2] >= target_z  # 立方体 z 是否达到阈值
        xy_error = torch.linalg.norm(  # 计算立方体与目标在 xy 平面的距离
            cube_position[..., :2] - target_position[..., :2],  # xy 坐标差
            dim=-1,  # 沿最后一维求范数
        )

        # success if xy distance is below 5cm
        # 成功条件之二：xy 距离小于 5 厘米
        is_xy_aligned = xy_error <= 0.05  # xy 距离是否小于等于 5 厘米
        return is_xy_aligned & is_height_reached  # 同时满足 xy 对齐和高度达到才成功

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定
        """Fail if the cube falls below the table, matching Isaac Lab lift."""  # 方法文档字符串：立方体掉到桌面以下则失败（对齐 Isaac Lab lift）
        cube_position = _as_feature_batch(obs["state"]["other"]["cube_pos"])  # 立方体位置转特征批次
        return cube_position[..., 2] < -0.05  # 立方体 z 坐标低于 -0.05 米视为失败
