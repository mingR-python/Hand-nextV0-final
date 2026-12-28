# 模块说明：定义机械臂与夹爪共享同一实体的机器人封装。
"""Define a robot whose manipulator and gripper share one entity."""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from typing import Any  # 导入 Any 类型，用于观测字典值注解

import genesis as gs  # 导入 Genesis 仿真引擎并简写为 gs
import torch  # 导入 PyTorch 张量库
from gymnasium import spaces  # 导入 Gymnasium 动作空间定义

from dexsuite.controllers import make as make_ctrl  # 导入控制器工厂函数（别名 make_ctrl）
from dexsuite.core.components.arm import IntegratedManipulatorModel  # 导入一体化机械臂模型基类
from dexsuite.options import ControllerOptions  # 导入控制器选项类
from dexsuite.utils import get_device  # 导入获取全局设备的工具函数
from dexsuite.utils.action_utils import build_single_layout, dispatch  # 导入单臂动作布局构建与动作分发工具
from dexsuite.utils.robot_utils import (  # 从机器人工具模块导入若干辅助函数
    attach_tcp_anchor,  # 附加 TCP 可视化锚点
    get_end_effector_pose,  # 获取末端执行器位姿
    get_robot_morph,  # 获取机器人 Morph（资产配置）
    get_tool_center_point_pose,  # 获取工具中心点位姿
)
from dexsuite.utils.tactile_utils import RigidPadTactile  # 导入刚性触觉垫封装


class _HandProxy:  # 手部代理：为一体化机器人代码路径代理内置夹爪元数据
    """Proxy built-in gripper metadata for integrated robot code paths."""  # 说明：代理内置夹爪元数据

    def __init__(  # 构造方法
        self,  # 实例自身
        manipulator: IntegratedManipulatorModel,  # 暴露内置夹爪元数据的一体化机械臂模型
        device: torch.device,  # 代理张量使用的 torch 设备
    ):
        # 说明：初始化代理对象。
        """Initialize the object.

        Args:
        manipulator: Integrated manipulator model that exposes built-in gripper metadata.
        device: Torch device used for proxy tensors.
        """
        self.dof = int(getattr(manipulator, "builtin_gripper_dof", 0))  # 读取内置夹爪自由度数量
        self.device = device  # 保存设备
        self.root_link = getattr(  # 读取夹爪根连杆名（缺省用末端连杆）
            manipulator,  # 机械臂模型
            "builtin_gripper_root_link",  # 内置夹爪根连杆属性名
            manipulator.end_link,  # 缺省回退到末端连杆
        )
        self.control_dofs_index = list(manipulator.gripper_dofs_index)  # 记录夹爪关节的自由度下标
        self.tcp_pose = getattr(manipulator, "builtin_gripper_tcp_pose", None)  # 读取内置 TCP 位姿

        self.home_q = getattr(manipulator, "builtin_gripper_home_q", None)  # 读取夹爪标称位形
        self.q_lo = getattr(manipulator, "builtin_gripper_q_lo", None)  # 读取夹爪关节下限
        self.q_hi = getattr(manipulator, "builtin_gripper_q_hi", None)  # 读取夹爪关节上限
        self.kp = self._slice_joint_param(manipulator, "kp")  # 切片提取夹爪比例增益
        self.kv = self._slice_joint_param(manipulator, "kv")  # 切片提取夹爪微分增益
        self.force_range = self._slice_joint_param(manipulator, "force_range")  # 切片提取夹爪力矩限位

    def _slice_joint_param(  # 从整机参数中切片提取夹爪对应部分
        self,  # 实例自身
        manipulator: IntegratedManipulatorModel,  # 一体化机械臂模型
        name: str,  # 要提取的参数名
    ) -> torch.Tensor | None:  # 返回夹爪参数张量或 None
        value = getattr(manipulator, name, None)  # 读取整机参数（可能不存在）
        if value is None:  # 若不存在
            return None  # 返回 None

        tensor = torch.as_tensor(value, dtype=torch.float32, device=self.device)  # 转为设备上的 float32 张量
        tensor = tensor.reshape(-1).contiguous()  # 展平为一维连续张量
        if tensor.numel() == 1 and self.dof > 1:  # 若为单元素且夹爪多自由度
            return tensor.expand(self.dof).contiguous()  # 广播到夹爪自由度数量
        if tensor.numel() == self.dof:  # 若元素数正好等于夹爪自由度
            return tensor  # 直接返回
        if tensor.numel() != int(manipulator.dof):  # 若元素数也不等于整机自由度
            raise ValueError(  # 报参数长度错误
                f"{name} length {tensor.numel()} does not match gripper DoFs "  # 错误信息前半
                f"{self.dof} or manipulator DoFs {manipulator.dof}.",  # 错误信息后半
            )
        return tensor[self.control_dofs_index].contiguous()  # 按夹爪自由度下标切片并返回


class IntegratedRobot:  # 一体化机器人：含内置夹爪的单实体机器人
    # 说明：臂指令面向机械臂自由度，夹爪指令面向显式的全实体夹爪自由度下标；
    # 虽然 Genesis 将二者存于同一实体，观测仍将臂与手部状态分开暴露。
    # 属性 entity 为包含臂与夹爪的实体；arm_model 为一体化机械臂模型；hand_model 为代理内置夹爪元数据的代理；
    # arm_controller/gripper_controller 分别为机械臂/夹爪控制器；layout 为臂与夹爪指令的展平动作布局。
    """Represent a single-entity robot with a built-in gripper.

    Arm commands address the manipulator DoFs, while gripper commands address explicit full-entity gripper DoF indices. Observations expose arm and hand state separately even though Genesis stores them in one entity.

    Attributes:
        entity: Genesis entity containing the arm and gripper.
        arm_model: Integrated manipulator model.
        hand_model: Proxy exposing built-in gripper metadata.
        arm_controller: Controller for manipulator DoFs.
        gripper_controller: Controller for gripper DoFs.
        layout: Flat action layout for arm and gripper commands.
    """

    def __init__(  # 构造方法
        self,  # 实例自身
        *,  # 后续参数须以关键字传递
        manipulator: IntegratedManipulatorModel,  # 一体化机械臂模型实例
        arm_control_options: ControllerOptions,  # 臂控制器配置
        gripper_control_options: ControllerOptions | None,  # 夹爪控制器配置（可选）
        scene: gs.Scene,  # 拥有机器人实体的 Genesis 场景
        base_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),  # 基座世界位置（默认原点）
        quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),  # 基座世界姿态（默认单位四元数）
        visualize_tcp: bool = False,  # 是否可视化工具中心点（默认否）
    ):
        # 说明：初始化一体化机器人。
        """Initialize the object.

        Args:
        manipulator: Integrated manipulator model instance.
        arm_control_options: Configuration for the arm controller.
        gripper_control_options: Configuration for the gripper controller.
        scene: Genesis scene that owns the robot entity.
        base_pos: Robot base position `[x, y, z]` in world meters.
        quat: Robot base orientation `[w, x, y, z]` in world frame.
        visualize_tcp: Whether to visualize the tool center point. Defaults to False.
        """
        self.manip = manipulator  # 保存机械臂模型
        self.scene = scene  # 保存场景
        self.device = get_device()  # 获取全局设备并保存

        self.arm_ent = scene.add_entity(  # 在场景中添加机械臂实体
            get_robot_morph(manipulator, pos=base_pos, quat=quat),  # 用机械臂 Morph 及基座位姿
            material=gs.materials.Rigid(needs_coup=True, gravity_compensation=1.0),  # 刚性材质并启用重力补偿
            visualize_contact=bool(getattr(manipulator, "visualize_contact", False)),  # 是否可视化接触
        )
        self._link_names = [link.name for link in self.arm_ent.links]  # 收集实体所有连杆名
        self._eef_link_idx = self._link_names.index(self.manip.end_link)  # 查找末端连杆下标

        self.gripper = _HandProxy(self.manip, device=self.device)  # 创建内置夹爪代理
        self.hand_ent = self.arm_ent  # 手部实体即机械臂实体
        self.arm_ctrl = make_ctrl(  # 创建臂控制器
            arm_control_options,  # 臂控制器选项
            entity=self.arm_ent,  # 实体
            model=self.manip,  # 机械臂模型
        )

        self.hand_ctrl = None  # 夹爪控制器初始为空
        if gripper_control_options:  # 若提供了夹爪控制器选项
            self.hand_ctrl = make_ctrl(  # 创建夹爪控制器
                gripper_control_options,  # 夹爪控制器选项
                entity=self.arm_ent,  # 实体
                model=self.gripper,  # 夹爪代理模型
            )

        self.dof = int(self.manip.dof)  # 记录机械臂自由度数量
        self.tactile: RigidPadTactile | None = None  # 触觉封装初始为空

        attach_tcp_anchor(self, visualize_tcp)  # 按需附加 TCP 可视化锚点

    @property  # 属性装饰器
    def action_space(self) -> spaces.Box:  # 返回机器人展平动作空间
        """Get the robot's flat Gymnasium action space."""  # 说明：获取展平动作空间
        return self._layout.as_box()  # 返回动作布局对应的 Box 空间

    def apply_action(self, action) -> None:  # 将动作应用到机器人控制器
        # 说明：参数 action 为待校验或分发的动作张量。
        """Apply an action to the robot's controllers.

        Args:
            action: Action tensor to validate or dispatch.
        """
        if action.ndim == 1:  # 若为一维动作
            if action.numel() != self._act_dim:  # 若元素数与动作维度不符
                raise ValueError(  # 报数值错误
                    f"Expected ({self._act_dim},), got {tuple(action.shape)}",  # 期望与实际形状
                )
        elif action.ndim == 2:  # 若为二维动作（批处理）
            if action.shape[1] != self._act_dim:  # 若第二维与动作维度不符
                raise ValueError(  # 报数值错误
                    f"Expected (_, {self._act_dim}), got {tuple(action.shape)}",  # 期望与实际形状
                )
        else:  # 其他维度
            raise ValueError("Action must be 1D or 2D.")  # 报维度错误
        dispatch(self._layout, action)  # 通过动作布局分发动作

    def apply_action_validated(self, action: torch.Tensor) -> None:  # 直接应用动作（跳过形状/类型校验）
        # 说明：用于已在环境边界完成展平动作校验的热路径。
        """Apply an action without re-validating shape/dtype.

                Intended for hot paths that already validated the flat action at the
                environment boundary.

        Args:
            action: Action tensor to validate or dispatch.
        """
        dispatch(self._layout, action)  # 直接分发动作

    def install_pd(self) -> None:  # 初始化臂与夹爪的 PD 控制器
        """Initialize the PD controllers for the arm and gripper."""  # 说明：初始化臂与夹爪 PD 控制器
        self.arm_ctrl.post_build()  # 臂控制器后置构建（安装 PD 增益）
        if self.hand_ctrl:  # 若存在夹爪控制器
            self.hand_ctrl.post_build()  # 夹爪控制器后置构建
        tactile_enabled = bool(getattr(self.manip, "tactile", False))  # 读取是否启用触觉
        tactile_links = tuple(getattr(self.manip, "builtin_tactile_links", ()) or ())  # 读取触觉连杆名元组
        if tactile_enabled and tactile_links:  # 若启用触觉且有连杆
            self.tactile = RigidPadTactile(  # 创建刚性触觉垫封装
                self.hand_ent,  # 手部实体
                link_names=tactile_links,  # 触觉连杆名
                grid_size=getattr(self.manip, "builtin_tactile_grid_size", None),  # 力网格分辨率
                point_distance=float(  # 采样点间距（转浮点）
                    getattr(self.manip, "builtin_tactile_point_distance", 0.002)  # 缺省 0.002 米
                    or 0.002,  # 为空则回退 0.002 米
                ),
            )
        self._layout = build_single_layout(  # 构建单臂动作布局并保存
            arm_ctrl=self.arm_ctrl,  # 臂控制器
            grip_ctrl=self.hand_ctrl,  # 夹爪控制器（可能为 None）
        )
        self._act_dim = self._layout.total_dim  # 记录展平动作总维度

    def reset(self, env_idx=None) -> None:  # 将机器人复位到初始关节位形
        # 说明：参数 env_idx 为要复位或采样的环境下标，默认 None（全部）。
        """Reset the robot to its home joint configuration.

        Args:
            env_idx: Environment indices to reset or sample. Defaults to None.
        """
        self.arm_ctrl.reset(env_idx=env_idx)  # 复位臂控制器
        self.arm_ctrl.set_home_position(env_idx=env_idx)  # 将臂置回初始位置
        if self.hand_ctrl is not None:  # 若存在夹爪控制器
            self.hand_ctrl.reset(env_idx=env_idx)  # 复位夹爪控制器
            self.hand_ctrl.set_home_position(env_idx=env_idx)  # 将夹爪置回初始位置

    def get_obs(self) -> dict[str, Any]:  # 获取机器人观测字典
        """Retrieves the observation dictionary for the robot."""  # 说明：获取机器人观测
        qpos_full = self.arm_ent.get_dofs_position()  # 读取整机自由度位置
        qvel_full = self.arm_ent.get_dofs_velocity()  # 读取整机自由度速度
        qtorque_full = self.arm_ent.get_dofs_force()  # 读取整机自由度力矩

        eef_pos, eef_quat = get_end_effector_pose(  # 计算末端执行器位姿
            self.arm_ent,  # 实体
            self._eef_link_idx,  # 末端连杆下标
            qpos=qpos_full,  # 关节位置
        )
        manipulator_observation = {  # 组装机械臂观测字典
            "qpos": qpos_full,  # 关节位置
            "qvel": qvel_full,  # 关节速度
            "qtorque": qtorque_full,  # 关节力矩
            "eef_pos": eef_pos,  # 末端位置
            "eef_quat": eef_quat,  # 末端姿态
        }

        gripper_dofs = list(self.manip.gripper_dofs_index)  # 取夹爪自由度下标列表
        tcp_pos, tcp_quat = get_tool_center_point_pose(self)  # 计算工具中心点位姿
        gripper_observation = {  # 组装夹爪观测字典
            "qpos": qpos_full[..., gripper_dofs],  # 夹爪关节位置（按下标切片）
            "qvel": qvel_full[..., gripper_dofs],  # 夹爪关节速度
            "qtorque": qtorque_full[..., gripper_dofs],  # 夹爪关节力矩
            "tcp_pos": tcp_pos,  # 工具中心点位置
            "tcp_quat": tcp_quat,  # 工具中心点姿态
        }
        if self.tactile is not None:  # 若存在触觉封装
            gripper_observation["tactile"] = self.tactile.read()  # 读取触觉数据并加入夹爪观测

        return {"manipulator": manipulator_observation, "gripper": gripper_observation}  # 返回机械臂与夹爪观测
