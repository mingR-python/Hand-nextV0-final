# 模块说明：定义由分离的机械臂与夹爪构建的机器人。
"""Define a robot built from a separate manipulator and gripper."""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from typing import Any  # 导入 Any 类型，用于观测字典值注解

import genesis as gs  # 导入 Genesis 仿真引擎并简写为 gs
import torch  # 导入 PyTorch 张量库
from gymnasium import spaces  # 导入 Gymnasium 动作空间定义

from dexsuite.controllers import make as make_ctrl  # 导入控制器工厂函数（别名 make_ctrl）
from dexsuite.core.components.arm import ModularManipulatorModel  # 导入模块化机械臂模型基类
from dexsuite.core.components.gripper import GripperModel  # 导入夹爪模型基类
from dexsuite.core.components.mount import GripperMount  # 导入安装座类
from dexsuite.options import ControllerOptions  # 导入控制器选项类
from dexsuite.utils import get_device  # 导入获取全局设备的工具函数
from dexsuite.utils.action_utils import build_single_layout, dispatch  # 导入单臂动作布局构建与动作分发工具
from dexsuite.utils.robot_utils import (  # 从机器人工具模块导入若干辅助函数
    attach_tcp_anchor,  # 附加 TCP 可视化锚点
    create_mount_morph,  # 创建安装座 Morph
    get_end_effector_pose,  # 获取末端执行器位姿
    get_robot_morph,  # 获取机器人 Morph（资产配置）
    get_tool_center_point_pose,  # 获取工具中心点位姿
    link_entities,  # 将两个实体以固定关节连接
)
from dexsuite.utils.tactile_utils import RigidPadTactile  # 导入刚性触觉垫封装


class ModularRobot:  # 模块化机器人：带已安装夹爪的机器人
    # 说明：机械臂与夹爪是两个独立 Genesis 实体，构建后用固定安装座连接；展平动作通过共享动作布局分发。
    # 属性 arm_entity 为机械臂实体；hand_entity 为夹爪实体；mount 为臂与夹爪间的安装座变换；
    # arm_controller/gripper_controller 分别为机械臂/夹爪控制器；layout 为臂与夹爪指令的展平动作布局。
    """Represent a modular robot with a mounted gripper.

    The manipulator and gripper are separate Genesis entities linked by a fixed mount after construction. Flat actions are dispatched through the shared action layout.

    Attributes:
        arm_entity: Genesis entity for the manipulator.
        hand_entity: Genesis entity for the gripper.
        mount: Mount transform between arm and gripper frames.
        arm_controller: Controller for manipulator DoFs.
        gripper_controller: Controller for gripper DoFs.
        layout: Flat action layout for arm and gripper commands.
    """

    def __init__(  # 构造方法
        self,  # 实例自身
        *,  # 后续参数须以关键字传递
        manipulator: ModularManipulatorModel,  # 模块化机械臂模型实例
        gripper: GripperModel,  # 要安装的夹爪模型实例
        arm_control_options: ControllerOptions,  # 臂控制器配置
        gripper_control_options: ControllerOptions,  # 夹爪控制器配置
        scene: gs.Scene,  # 拥有机器人实体的 Genesis 场景
        base_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),  # 基座世界位置（默认原点）
        quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),  # 基座世界姿态（默认单位四元数）
        visualize_tcp: bool = False,  # 是否可视化工具中心点（默认否）
    ):
        # 说明：初始化模块化机器人。
        """Initialize the object.

        Args:
        manipulator: Modular manipulator model instance.
        gripper: Gripper model instance to attach.
        arm_control_options: Configuration for the arm controller.
        gripper_control_options: Configuration for the gripper controller.
        scene: Genesis scene that owns the robot entities.
        base_pos: Robot base position `[x, y, z]` in world meters.
        quat: Robot base orientation `[w, x, y, z]` in world frame.
        visualize_tcp: Whether to visualize the tool center point. Defaults to False.
        """
        self.manip = manipulator  # 保存机械臂模型
        self.gripper = gripper  # 保存夹爪模型
        self.scene = scene  # 保存场景
        self.device = get_device()  # 获取全局设备并保存

        self.arm_ent = scene.add_entity(  # 在场景中添加机械臂实体
            get_robot_morph(manipulator, pos=base_pos, quat=quat),  # 用机械臂 Morph 及基座位姿
            material=gs.materials.Rigid(needs_coup=True, gravity_compensation=1.0),  # 刚性材质并启用重力补偿
        )
        self._link_names = [link.name for link in self.arm_ent.links]  # 收集机械臂实体所有连杆名
        self._eef_link_idx = self._link_names.index(self.manip.end_link)  # 查找末端连杆下标
        gripper_key = str(  # 取夹爪实例的注册名（实例优先，类属性回退）
            getattr(  # 读取夹爪的注册名属性
                gripper,  # 夹爪实例
                "_registry_name",  # 实例级注册名
                getattr(gripper.__class__, "_registry_name", ""),  # 缺省回退到类级注册名
            ),
        )
        adapter_config = manipulator.adapters.get(gripper_key)  # 按夹爪注册键查找适配器配置
        canonical_gripper_key = str(getattr(gripper.__class__, "_registry_name", ""))  # 取类级规范注册名
        if adapter_config is None and canonical_gripper_key != gripper_key:  # 若实例键未命中且类键不同
            adapter_config = manipulator.adapters.get(canonical_gripper_key)  # 再用类级规范名查找
        if adapter_config is None:  # 若仍未找到适配器
            available_adapters = ", ".join(sorted(manipulator.adapters.keys()))  # 列出可用适配器
            raise ValueError(  # 报缺少适配器错误
                f"Adapter missing: manipulator '{manipulator.__class__._registry_name}' "  # 错误信息前半
                f"has no mount for gripper '{gripper_key}'. "  # 错误信息中段
                f"Available: [{available_adapters}]",  # 可用适配器列表
            )
        adapter_config = dict(adapter_config)  # 复制适配器配置（避免改原字典）
        parent_link = str(adapter_config.pop("parent_link", manipulator.end_link))  # 取父连杆名（缺省末端连杆）
        mount = GripperMount(**adapter_config)  # 用剩余配置构造安装座
        mount_morph = create_mount_morph(mount)  # 由安装座创建 Morph（无几何则为空）
        mount_ent = None  # 安装座实体初始为空

        if mount_morph:  # 若安装座有 Morph
            mount_ent = scene.add_entity(  # 在场景中添加安装座实体
                mount_morph,  # 安装座 Morph
                material=gs.materials.Rigid(needs_coup=True, gravity_compensation=1.0),  # 刚性材质并启用重力补偿
            )
            link_entities(  # 将机械臂实体与安装座实体连接
                self.arm_ent,  # 父实体（机械臂）
                mount_ent,  # 子实体（安装座）
                parent_link_name=parent_link,  # 父连杆名
                child_link_name=mount_ent.links[0].name,  # 子连杆名（安装座首连杆）
            )
            parent_link = mount_ent.links[0].name  # 更新父连杆为安装座首连杆

        self.hand_ent = scene.add_entity(  # 在场景中添加夹爪实体
            get_robot_morph(  # 用夹爪 Morph 及安装座相对位姿
                gripper,  # 夹爪模型
                pos=mount.gripper_pos,  # 夹爪相对安装座位置
                quat=mount.gripper_quat,  # 夹爪相对安装座姿态
            ),
            material=gs.materials.Rigid(  # 刚性材质
                needs_coup=True,  # 需要耦合
                gravity_compensation=1.0,  # 重力补偿系数 1.0
            ),
            visualize_contact=bool(getattr(gripper, "visualize_contact", False)),  # 是否可视化接触
        )

        link_entities(  # 将父实体与夹爪实体连接
            mount_ent or self.arm_ent,  # 父实体（有安装座用安装座，否则用机械臂）
            self.hand_ent,  # 子实体（夹爪）
            parent_link_name=parent_link,  # 父连杆名
            child_link_name=gripper.root_link,  # 子连杆名（夹爪根连杆）
        )
        self.arm_ctrl = make_ctrl(  # 创建臂控制器
            arm_control_options,  # 臂控制器选项
            entity=self.arm_ent,  # 机械臂实体
            model=self.manip,  # 机械臂模型
        )
        self.hand_ctrl = make_ctrl(  # 创建夹爪控制器
            gripper_control_options,  # 夹爪控制器选项
            entity=self.hand_ent,  # 夹爪实体
            model=self.gripper,  # 夹爪模型
        )
        self.dof = int(self.manip.dof) + int(self.gripper.dof)  # 总自由度为臂与夹爪之和
        self.tactile: RigidPadTactile | None = None  # 触觉封装初始为空
        self._layout = None  # 动作布局初始为空
        self._act_dim = None  # 展平动作维度初始为空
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
        self.arm_ctrl.post_build()  # 臂控制器后置构建
        self.hand_ctrl.post_build()  # 夹爪控制器后置构建
        tactile_enabled = bool(getattr(self.gripper, "tactile", False))  # 读取是否启用触觉
        tactile_links = tuple(getattr(self.gripper, "tactile_links", ()) or ())  # 读取触觉连杆名元组
        if tactile_enabled and tactile_links:  # 若启用触觉且有连杆
            self.tactile = RigidPadTactile(  # 创建刚性触觉垫封装
                self.hand_ent,  # 夹爪实体
                link_names=tactile_links,  # 触觉连杆名
                grid_size=getattr(self.gripper, "tactile_grid_size", None),  # 力网格分辨率
                point_distance=float(  # 采样点间距（转浮点）
                    getattr(self.gripper, "tactile_point_distance", 0.002) or 0.002,  # 缺省 0.002 米，为空回退 0.002
                ),
            )
        self._layout = build_single_layout(  # 构建单臂动作布局并保存
            arm_ctrl=self.arm_ctrl,  # 臂控制器
            grip_ctrl=self.hand_ctrl,  # 夹爪控制器
        )
        self._act_dim = self._layout.total_dim  # 记录展平动作总维度

    def reset(self, env_idx=None) -> None:  # 将臂与夹爪复位到初始关节位形
        # 说明：参数 env_idx 为要复位的环境下标（可选，None 表示全部）。
        """Reset the arm and gripper to their home joint configurations.

        Args:
            env_idx: Optional indices of environments to reset. If None, resets all.
        """
        self.arm_ctrl.reset(env_idx=env_idx)  # 复位臂控制器
        self.hand_ctrl.reset(env_idx=env_idx)  # 复位夹爪控制器
        self.arm_ctrl.set_home_position(env_idx=env_idx)  # 将臂置回初始位置
        self.hand_ctrl.set_home_position(env_idx=env_idx)  # 将夹爪置回初始位置

    def get_obs(self) -> dict[str, Any]:  # 获取机器人观测字典
        """Retrieves the observation dictionary for the robot."""  # 说明：获取机器人观测
        qpos_arm = self.arm_ent.get_dofs_position()  # 读取机械臂关节位置
        qvel_arm = self.arm_ent.get_dofs_velocity()  # 读取机械臂关节速度
        qtorque_arm = self.arm_ent.get_dofs_force()  # 读取机械臂关节力矩

        qpos_hand = self.hand_ent.get_dofs_position()  # 读取夹爪关节位置
        qvel_hand = self.hand_ent.get_dofs_velocity()  # 读取夹爪关节速度
        qtorque_hand = self.hand_ent.get_dofs_force()  # 读取夹爪关节力矩

        eef_pos, eef_quat = get_end_effector_pose(  # 计算末端执行器位姿
            self.arm_ent,  # 机械臂实体
            self._eef_link_idx,  # 末端连杆下标
            qpos=qpos_arm,  # 机械臂关节位置
        )
        manipulator_observation = {  # 组装机械臂观测字典
            "qpos": qpos_arm,  # 关节位置
            "qvel": qvel_arm,  # 关节速度
            "qtorque": qtorque_arm,  # 关节力矩
            "eef_pos": eef_pos,  # 末端位置
            "eef_quat": eef_quat,  # 末端姿态
        }
        tcp_pos, tcp_quat = get_tool_center_point_pose(self)  # 计算工具中心点位姿
        gripper_observation = {  # 组装夹爪观测字典
            "qpos": qpos_hand,  # 夹爪关节位置
            "qvel": qvel_hand,  # 夹爪关节速度
            "qtorque": qtorque_hand,  # 夹爪关节力矩
            "tcp_pos": tcp_pos,  # 工具中心点位置
            "tcp_quat": tcp_quat,  # 工具中心点姿态
        }
        if self.tactile is not None:  # 若存在触觉封装
            if bool(getattr(self, "tactile_summary_only", False)):  # 若要求仅返回触觉摘要
                gripper_observation["tactile"] = self.tactile.read_summary()  # 写入触觉摘要
            else:  # 否则
                gripper_observation["tactile"] = self.tactile.read()  # 写入完整触觉数据

        return {"manipulator": manipulator_observation, "gripper": gripper_observation}  # 返回机械臂与夹爪观测
