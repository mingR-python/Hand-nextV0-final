"""Single-arm tool-hang rigid environment.

The robot must hang a ratcheting wrench on a hook frame mounted to a stand.
"""

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

import math  # 数学函数库，用于三角函数与圆周率计算
from typing import Any  # 类型注解 Any，表示任意类型

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # DexSuite 环境基类
from dexsuite.utils import get_object_path  # 获取任务物体资产路径
from dexsuite.utils.orientation_utils import (  # 姿态与四元数工具函数
    quat_to_rotmat_wxyz_torch,  # wxyz 顺序四元数转旋转矩阵
    rpy_to_quat_wxyz_torch,  # 欧拉角(RPY)转 wxyz 四元数
)

# Simulation
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 1  # 每个控制步的物理子步数
HORIZON = 1000  # 单回合最大步数

# Robosuite-inspired placement (offsets from stand in world XY).
# Robosuite (table frame): stand x=-0.08, frame x=-0.04, tool x=0.04  -> relative: +0.04, +0.12
FRAME_X_CENTER = 0.04  # 挂钩框架相对支架中心的 X 偏移（米）
FRAME_Y_CENTER = -0.24  # 挂钩框架相对支架中心的 Y 偏移（米）
TOOL_X_CENTER = 0.12  # 扳手相对支架中心的 X 偏移（米）
TOOL_Y_CENTER = -0.20  # 扳手相对支架中心的 Y 偏移（米）

FRAME_XY_TOL = 0.02  # 框架 XY 位置的随机扰动幅度（米）
TOOL_XY_TOL = 0.02  # 扳手 XY 位置的随机扰动幅度（米）

# Robosuite-inspired default rotations.
FRAME_PITCH_CENTER = (-math.pi / 2.0) + (math.pi / 6.0)  # 框架中心俯仰角（弧度）
FRAME_PITCH_TOL = math.pi / 18.0  # 框架俯仰角随机扰动幅度（弧度）
TOOL_YAW_CENTER = (-math.pi / 2.0) - (math.pi / 9.0)  # 扳手中心偏航角（弧度）
TOOL_YAW_TOL = math.pi / 18.0  # 扳手偏航角随机扰动幅度（弧度）

# Success checks (geometry only; no contact checks).
BASE_UP_COS_THR = math.cos(math.pi / 18.0)  # 10 degrees  # 支架竖直判定阈值（10 度对应余弦值）
FRAME_INSERT_DIST_THR = 0.05  # 框架底部插入距离阈值（米）
TOOL_LINE_DIST_THR = 0.0105 - 0.00375  # inner_radius_1 - frame_thickness/2  # 挂孔到挂钩直线的距离阈值（米）
TOOL_INSERT_MIN = 0.05  # 扳手最小插入深度比例

# Local site/feature points (from the MJCF assets, body frame coordinates).
STAND_BASE_CENTER_LOCAL = (0.0, 0.0, -0.075)  # 支架底座中心在支架局部坐标系的坐标
FRAME_HANG_SITE_LOCAL = (-0.0475, 0.0, 0.08625)  # 挂钩悬挂端点在框架局部坐标系的坐标
FRAME_INTERSECTION_SITE_LOCAL = (0.04375, 0.0, 0.08625)  # 挂钩转角交点在框架局部坐标系的坐标
FRAME_TIP_SITE_LOCAL = (0.04375, 0.0, -0.13445)  # 框架底部尖端在框架局部坐标系的坐标
TOOL_HOLE1_CENTER_LOCAL = (-0.093, 0.0, 0.0)  # 扳手第一个挂孔中心在扳手局部坐标系的坐标


@register_env("tool_hang")  # 将类注册为名为 tool_hang 的环境
class ToolHangEnv(BaseEnv):  # 单臂工具悬挂环境类，继承基础环境
    """Rigid single-arm environment for hanging a wrench on a hook frame."""

    def _batch_size(self, envs_idx: torch.Tensor | None) -> int:  # 计算当前批次大小
        return int(self.n_envs) if envs_idx is None else int(envs_idx.numel())  # 未指定索引时用环境总数，否则用索引数量

    def _maybe_squeeze0(self, x: torch.Tensor, envs_idx: torch.Tensor | None) -> torch.Tensor:  # 单环境时压缩批次维度
        if envs_idx is None and self.n_envs == 1 and x.ndim == 2 and x.shape[0] == 1:  # 单环境且二维张量首维为 1
            return x.squeeze(0)  # 移除第 0 维，得到一维张量
        return x  # 否则原样返回

    @staticmethod  # 声明为静态方法，无需访问实例
    def _site_world_pos(  # 将刚体局部站点坐标转换到世界坐标
        body_pos: torch.Tensor,  # 刚体世界位置
        body_quat: torch.Tensor,  # 刚体世界姿态（wxyz 四元数）
        site_local_xyz: tuple[float, float, float],  # 站点在刚体局部坐标系的坐标
    ) -> torch.Tensor:  # 返回世界坐标张量
        local = torch.as_tensor(site_local_xyz, dtype=body_pos.dtype, device=body_pos.device)  # 局部坐标转为张量并对齐类型与设备
        return body_pos + (quat_to_rotmat_wxyz_torch(body_quat) @ local)  # 旋转到世界系后叠加刚体位置

    def __init__(  # 构造函数
        self,  # 实例自身
        *,  # 后续参数仅允许关键字传入
        robot,  # 机器人配置
        cameras,  # 相机配置
        sim,  # 仿真配置
        render_mode: str | None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kw,  # 其余场景关键字参数
    ):  # 参数列表结束
        """Initialize the tool-hang environment."""
        super().__init__(  # 调用基类初始化
            robot_options=robot,  # 机器人选项
            cameras_options=cameras,  # 相机选项
            sim_options=sim,  # 仿真选项
            render_mode=render_mode,  # 渲染模式透传
            seed=seed,  # 随机种子透传
            sim_dt=SIM_DT,  # 仿真时间步长 0.01 秒
            substeps=SUBSTEPS,  # 每个控制步的物理子步数
            horizon=HORIZON,  # 回合最大步数
            **scene_kw,  # 其余场景参数透传
        )  # 调用结束

    def _setup_scene(self) -> None:  # 构建场景实体
        wrench_path = get_object_path("task/ratcheting_wrench")  # 获取棘轮扳手资产路径
        hook_frame_path = get_object_path("task/hook_frame")  # 获取挂钩框架资产路径
        stand_path = get_object_path("task/stand_with_mount")  # 获取带安装座支架资产路径

        self.wrench = self.scene.add_entity(  # 向场景添加扳手实体
            gs.morphs.MJCF(file=str(wrench_path), collision=True),  # 以 MJCF 模型加载并启用碰撞
            material=gs.materials.Rigid(),  # 使用刚体材质
        )  # 扳手实体添加结束
        self.hook_frame = self.scene.add_entity(  # 向场景添加挂钩框架实体
            gs.morphs.MJCF(file=str(hook_frame_path), collision=True),  # 以 MJCF 模型加载并启用碰撞
            material=gs.materials.Rigid(),  # 使用刚体材质
        )  # 挂钩框架实体添加结束
        self.stand_with_mount = self.scene.add_entity(  # 向场景添加带安装座支架实体
            gs.morphs.MJCF(file=str(stand_path), collision=True),  # 以 MJCF 模型加载并启用碰撞
            material=gs.materials.Rigid(),  # 使用刚体材质
        )  # 支架实体添加结束

    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始时随机化各物体位姿
        batch_size = self._batch_size(envs_idx)  # 计算批次大小
        dev = self.device  # 获取当前计算设备

        stand_center = self.world_aabb.center().to(device=dev, dtype=torch.float32).reshape(1, 3)  # 取支架包围盒中心并转为单行三维张量
        stand_pos = stand_center.repeat(batch_size, 1)  # 将支架位置复制到整批
        self.stand_with_mount.set_pos(self._maybe_squeeze0(stand_pos, envs_idx), envs_idx=envs_idx)  # 设置支架位置（米）

        stand_xy = stand_center[:, :2]  # 取支架中心的 XY 坐标
        frame_xy_anchor = stand_xy + torch.tensor(  # 计算挂钩框架的 XY 锚点
            [FRAME_X_CENTER, FRAME_Y_CENTER],  # 框架相对支架的 XY 偏移
            dtype=torch.float32,  # 指定数据类型为 float32
            device=dev,  # 指定计算设备
        ).reshape(1, 2)  # 调整形状为单行二维
        tool_xy_anchor = stand_xy + torch.tensor(  # 计算扳手的 XY 锚点
            [TOOL_X_CENTER, TOOL_Y_CENTER],  # 扳手相对支架的 XY 偏移
            dtype=torch.float32,  # 指定数据类型为 float32
            device=dev,  # 指定计算设备
        ).reshape(1, 2)  # 调整形状为单行二维

        frame_xy = frame_xy_anchor + (torch.rand(batch_size, 2, device=dev) * 2.0 - 1.0) * FRAME_XY_TOL  # 在框架锚点附近均匀随机扰动
        tool_xy = tool_xy_anchor + (torch.rand(batch_size, 2, device=dev) * 2.0 - 1.0) * TOOL_XY_TOL  # 在扳手锚点附近均匀随机扰动

        frame_pos = torch.cat([frame_xy, stand_pos[:, 2:3]], dim=1)  # 拼接 XY 与支架高度得到框架三维位置
        tool_pos = torch.cat([tool_xy, stand_pos[:, 2:3]], dim=1)  # 拼接 XY 与支架高度得到扳手三维位置

        self.hook_frame.set_pos(self._maybe_squeeze0(frame_pos, envs_idx), envs_idx=envs_idx)  # 设置挂钩框架位置（米）
        self.wrench.set_pos(self._maybe_squeeze0(tool_pos, envs_idx), envs_idx=envs_idx)  # 设置扳手位置（米）

        stand_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev).reshape(1, 4)  # 支架初始姿态为单位四元数（wxyz）
        self.stand_with_mount.set_quat(  # 设置支架姿态
        self._maybe_squeeze0(stand_quat.repeat(batch_size, 1), envs_idx),  # 将单位姿态复制到整批（保持原缩进）
        envs_idx=envs_idx,  # 目标环境索引
        )  # 支架姿态设置结束

        frame_pitch = FRAME_PITCH_CENTER + (torch.rand(batch_size, device=dev) * 2.0 - 1.0) * FRAME_PITCH_TOL  # 在中心俯仰角附近随机扰动
        frame_quat = rpy_to_quat_wxyz_torch(  # 由 RPY 欧拉角构造框架姿态四元数
            torch.stack(  # 沿新维度堆叠三个欧拉角
                [  # 欧拉角列表开始
                    torch.zeros(batch_size, device=dev),  # 滚转角恒为 0
                    frame_pitch,  # 俯仰角（弧度）
                    torch.zeros(batch_size, device=dev),  # 偏航角恒为 0
                ],  # 欧拉角列表结束
                dim=1,  # 沿第 1 维堆叠成 N×3
            ),  # torch.stack 调用结束
        )  # 框架四元数构造结束
        self.hook_frame.set_quat(self._maybe_squeeze0(frame_quat, envs_idx), envs_idx=envs_idx)  # 设置挂钩框架姿态

        tool_yaw = TOOL_YAW_CENTER + (torch.rand(batch_size, device=dev) * 2.0 - 1.0) * TOOL_YAW_TOL  # 在中心偏航角附近随机扰动
        tool_quat = rpy_to_quat_wxyz_torch(  # 由 RPY 欧拉角构造扳手姿态四元数
            torch.stack(  # 沿新维度堆叠三个欧拉角
                [  # 欧拉角列表开始
                    torch.zeros(batch_size, device=dev),  # 滚转角恒为 0
                    torch.zeros(batch_size, device=dev),  # 俯仰角恒为 0
                    tool_yaw,  # 偏航角（弧度）
                ],  # 欧拉角列表结束
                dim=1,  # 沿第 1 维堆叠成 N×3
            ),  # torch.stack 调用结束
        )  # 扳手四元数构造结束
        self.wrench.set_quat(self._maybe_squeeze0(tool_quat, envs_idx), envs_idx=envs_idx)  # 设置扳手姿态

    def _get_extra_obs(self) -> dict[str, Any]:  # 返回附加观测字典
        return {  # 字典内容开始
            "wrench_pos": self.wrench.get_pos(),  # 扳手世界位置
            "wrench_quat": self.wrench.get_quat(),  # 扳手世界姿态四元数
            "hook_frame_pos": self.hook_frame.get_pos(),  # 挂钩框架世界位置
            "hook_frame_quat": self.hook_frame.get_quat(),  # 挂钩框架世界姿态四元数
            "stand_pos": self.stand_with_mount.get_pos(),  # 支架世界位置
            "stand_quat": self.stand_with_mount.get_quat(),  # 支架世界姿态四元数
        }  # 字典内容结束

    def _check_frame_assembled(self, other: dict[str, torch.Tensor]) -> torch.Tensor:  # 检查挂钩框架是否正确安装到支架
        stand_pos = other["stand_pos"]  # 取出支架位置
        stand_quat = other["stand_quat"]  # 取出支架姿态四元数
        frame_pos = other["hook_frame_pos"]  # 取出挂钩框架位置
        frame_quat = other["hook_frame_quat"]  # 取出挂钩框架姿态四元数

        stand_up = quat_to_rotmat_wxyz_torch(stand_quat)[..., :, 2]  # 取支架局部 Z 轴在世界系中的方向
        base_shaft_is_vertical = stand_up[..., 2] >= BASE_UP_COS_THR  # 判断支架立杆是否竖直

        base_pos = self._site_world_pos(stand_pos, stand_quat, STAND_BASE_CENTER_LOCAL)  # 支架底座中心的世界坐标
        bottom_hook_pos = self._site_world_pos(frame_pos, frame_quat, FRAME_TIP_SITE_LOCAL)  # 框架底部尖端的世界坐标
        insertion_dist = torch.linalg.norm(bottom_hook_pos - base_pos, dim=-1)  # 尖端到底座中心的距离（米）
        bottom_is_close_enough = insertion_dist < FRAME_INSERT_DIST_THR  # 判断是否插入到位

        return (base_shaft_is_vertical & bottom_is_close_enough).reshape(-1)  # 同时满足竖直与插入距离时返回真

    def _check_tool_on_frame(self, other: dict[str, torch.Tensor]) -> torch.Tensor:  # 检查扳手是否挂在挂钩上
        tool_pos = other["wrench_pos"]  # 取出扳手位置
        tool_quat = other["wrench_quat"]  # 取出扳手姿态四元数
        frame_pos = other["hook_frame_pos"]  # 取出挂钩框架位置
        frame_quat = other["hook_frame_quat"]  # 取出挂钩框架姿态四元数

        hook_endpoint = self._site_world_pos(frame_pos, frame_quat, FRAME_HANG_SITE_LOCAL)  # 挂钩悬挂端点的世界坐标
        hook_corner = self._site_world_pos(frame_pos, frame_quat, FRAME_INTERSECTION_SITE_LOCAL)  # 挂钩转角交点的世界坐标
        frame_hook_vec = hook_corner - hook_endpoint  # 由端点指向转角的向量
        frame_hook_len = torch.linalg.norm(frame_hook_vec, dim=-1).clamp_min(1e-9)  # 向量长度，并限制最小值避免除零
        frame_hook_dir = frame_hook_vec / frame_hook_len.unsqueeze(-1)  # 归一化得到挂钩方向

        tool_hole_center = self._site_world_pos(tool_pos, tool_quat, TOOL_HOLE1_CENTER_LOCAL)  # 扳手挂孔中心的世界坐标
        tool_vec = tool_hole_center - hook_endpoint  # 挂孔中心相对悬挂端点的向量
        tool_dot = (tool_vec * frame_hook_dir).sum(dim=-1)  # 在挂钩方向上的投影长度
        tool_proj = tool_dot.unsqueeze(-1) * frame_hook_dir  # 投影向量
        dist_to_hook_line = torch.linalg.norm(tool_vec - tool_proj, dim=-1)  # 挂孔到挂钩直线的垂直距离（米）
        tool_hole_is_close_enough = dist_to_hook_line < TOOL_LINE_DIST_THR  # 判断距离是否足够近

        normalized_dist = tool_dot / frame_hook_len  # 归一化插入深度（占挂钩长度的比例）
        tool_is_inserted_far_enough = (normalized_dist > TOOL_INSERT_MIN) & (normalized_dist < 1.0)  # 深度需超过下限且不超过全长

        return (tool_hole_is_close_enough & tool_is_inserted_far_enough).reshape(-1)  # 同时满足距离与深度时返回真

    def _is_success(self, obs) -> torch.Tensor:  # 判断当前是否成功
        other = obs["state"]["other"]  # 从观测中取出其他实体的状态
        return self._check_frame_assembled(other) & self._check_tool_on_frame(other)  # 框架已安装且扳手已挂上

    def _compute_reward(self, obs) -> torch.Tensor:  # 计算奖励
        return self._is_success(obs).to(dtype=torch.float32, device=self.device)  # 成功为 1 否则为 0，并转为 float32
