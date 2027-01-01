"""创建 Franka 和 Allegro 的三类别分类桌面场景。"""

from __future__ import annotations  # 启用延迟注解求值，允许前向引用类型

from math import atan2, pi  # 导入反三角函数 atan2 与圆周率 pi，用于偏航角计算

import genesis as gs  # Genesis 物理仿真引擎
import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # DexSuite 环境基类
from dexsuite.models.manipulators.franka.franka import FrankaArm  # Franka 机械臂模型
from dexsuite.utils.orientation_utils import (  # 姿态四元数工具函数
    quat_mul_wxyz_torch,  # wxyz 顺序的四元数乘法
    quat_to_rotmat_wxyz_torch,  # 四元数转旋转矩阵
    yaw_quat_wxyz_torch,  # 偏航角构造四元数
)
from dexsuite.utils.robot_utils import get_tool_center_point_pose  # 获取末端工具中心点(TCP)位姿

from .layout import (  # 从场景布局模块导入
    CLASSES,  # 物体类别定义（立方体/球体/圆柱体）
    INSTANCES_PER_CLASS,  # 每类物体实例数
    INSTANCES_PER_SHAPE,  # 每个形状的实例数（3）
    SHADE_LEVELS,  # 三档亮度（深/中/浅）
    SHAPES,  # 只含几何的形状定义
    SHAPE_COLOR_COMBOS,  # 形状×实例组合序列
    TARGET_COLORS,  # 三个放置区的颜色（旧任务）
    TARGET_HALF_SIZE,  # 放置区半边长
    TARGET_THICKNESS,  # 放置区厚度
    TARGET_XY,  # 三个放置区的桌面坐标
    SamplingArea,  # 采样区域数据类
    measure_radius,  # 测量工作空间可达半径
    sample_objects,  # 采样物体摆放位置
    sample_shape_color_objects,  # 采样形状×实例组合的位置
)
import colorsys  # HSV 转 RGB（生成随机颜色）
from .grasp_expert import grasp_contacts  # 手部接触位掩码
from .placement import PLACEMENT_EXTENTS, PLATE_EXTENTS, SLOT_EXTENTS, THREE_OBJECT_EXTENTS, placed_in_zone, placement_slots  # 放置区、色板尺寸与落点

APPROACH_HEIGHT = 0.08  # 接近桌面的悬停高度（米）
IK_POSITION_TOLERANCE = 0.002  # 逆运动学位置求解容差（米）
IK_ROTATION_TOLERANCE = 0.025  # 逆运动学旋转求解容差（弧度）
TARGET_LIFT = 0.001  # 放置区离桌面微升高度（米）


@register_env("sorting_demo")  # 将类注册为名为 sorting_demo 的环境
class SortingDemoEnv(BaseEnv):
    """单环境场景，供多物体视觉与网络输入的联调使用。"""

    target_extents = (TARGET_HALF_SIZE, TARGET_HALF_SIZE)  # 放置区默认尺寸（演示环境两个落点）
    instances_per_class = INSTANCES_PER_CLASS  # 每类物体数量
    episode_horizon = 200  # 单回合最大步数

    def __init__(self, *, robot, cameras, sim, render_mode=None):
        if (  # 校验环境配置必须满足分类演示的要求
            sim.n_envs != 1  # 必须是单环境
            or robot.type_of_robot != "single"  # 必须是单臂模式
            or robot.single.manipulator != "franka"  # 机械臂必须是 Franka
            or robot.single.gripper not in {"allegro", "allegro_right"}  # 手必须是右手 Allegro
        ):
            raise ValueError("分类演示需要一个 Franka 与右手 Allegro 仿真环境。")  # 不满足则报错
        self._rng = np.random.default_rng(0)  # 创建默认随机数生成器（种子 0）
        self.sampling_area: SamplingArea | None = None  # 采样区域初始为空，首次回合时测量
        super().__init__(  # 调用基类初始化
            robot_options=robot,  # 机器人配置
            cameras_options=cameras,  # 相机配置
            sim_options=sim,  # 仿真配置
            render_mode=render_mode,  # 渲染模式
            sim_dt=0.01,  # 仿真时间步长 0.01 秒
            substeps=1,  # 每个控制步的物理子步数
            horizon=self.episode_horizon,  # 回合长度
        )

    def reset(self, *, seed=None, options=None):
        """使用给定随机种子重新生成物体布局。"""
        if seed is not None:  # 若指定了随机种子
            self._rng = np.random.default_rng(seed)  # 用该种子重建随机数生成器
        return super().reset(seed=seed, options=options)  # 调用基类 reset 完成重置

    def _setup_scene(self) -> None:
        self.objects = []  # 初始化物体实体列表
        shapes = (  # 三种类别对应的 Genesis 几何形状构造器
            lambda size: gs.morphs.Box(size=size),  # 立方体：盒体
            lambda size: gs.morphs.Sphere(radius=size[0]),  # 球体：按半径
            lambda size: gs.morphs.Cylinder(radius=size[0], height=size[1]),  # 圆柱体：按半径和高度
        )
        for spec, shape in zip(CLASSES, shapes):  # 遍历每种类别及其形状构造器
            for _ in range(self.instances_per_class):  # 每类生成指定数量的实例
                self.objects.append(self.scene.add_entity(  # 向场景添加刚体并记录
                    shape(spec.size),  # 按类别尺寸生成形状
                    material=gs.materials.Rigid(),  # 刚体材质
                    surface=gs.surfaces.Default(color=spec.color),  # 表面颜色
                ))
        self.targets = [  # 生成三个放置区实体
            self.scene.add_entity(  # 向场景添加一个放置区
                gs.morphs.Box(  # 放置区为扁平盒体
                    size=(*[2 * extent for extent in self.target_extents], TARGET_THICKNESS),  # 长宽=2*半边长，高=厚度
                    fixed=True,  # 固定不动
                    collision=False,  # 不参与碰撞（仅作视觉标记）
                ),
                surface=gs.surfaces.Default(color=color),  # 放置区颜色
            )
            for color in TARGET_COLORS  # 依次为三种颜色
        ]

    def _measure_workspace(self) -> None:
        arm = self.robot.arm_ent  # 获取机械臂实体
        self._ik_link = arm.get_link(FrankaArm.end_link)  # 记录末端连杆（用于逆运动学求解）
        self._ik_home = arm.get_qpos().detach().clone()  # 记录初始关节角作为 IK 初始猜测
        tcp_pos, _ = get_tool_center_point_pose(self.robot)  # 获取工具中心点位置
        self._eef_home_quat = self._ik_link.get_quat().clone()  # 记录末端初始姿态四元数
        eef_rotation = quat_to_rotmat_wxyz_torch(self._eef_home_quat)  # 姿态转旋转矩阵
        self._tcp_in_eef = (eef_rotation.T @ (tcp_pos - self._ik_link.get_pos())).contiguous()  # 计算 TCP 在末端坐标系中的偏移
        self._base_xy = tuple(arm.get_link(FrankaArm.root_link).get_pos()[:2].cpu().tolist())  # 记录机械臂基座水平坐标

        table = self.arena.table_ent  # 获取桌面实体
        if table is None or self.world_aabb is None:  # 若缺少桌面或工作空间包围盒
            raise RuntimeError("分类演示需要桌面和机械臂工作空间。")  # 报错
        table_low, table_high = table.get_AABB().cpu().numpy()  # 获取桌面包围盒
        self.table_z = float(table_high[2])  # 桌面高度为包围盒上表面 z
        self.approach_z = self.table_z + APPROACH_HEIGHT  # 接近高度 = 桌面高度 + 悬停高度
        low = tuple(np.maximum(table_low[:2], self.world_aabb.min[:2].cpu().numpy()).tolist())  # 采样区下界取桌面与工作空间交集
        high = tuple(np.minimum(table_high[:2], self.world_aabb.max[:2].cpu().numpy()).tolist())  # 采样区上界取交集
        radius = measure_radius(self._base_xy, low, high, self.is_reachable)  # 测量可达半径
        self.sampling_area = SamplingArea(self._base_xy, low, high, radius)  # 构造采样区域

        offsets = [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)]  # 放置区四角加中心的相对偏移
        for xy in TARGET_XY:  # 遍历每个放置区坐标
            corners_and_center = xy + np.array(offsets) * self.target_extents  # 计算放置区关键点坐标
            if any(  # 若任一点不满足约束
                not self.sampling_area.contains(point) or not self.is_reachable(*point)  # 检查包含性与可达性
                for point in corners_and_center  # 遍历放置区关键点
            ):
                raise RuntimeError(f"放置区 {xy.tolist()} 超出桌面可达范围。")  # 报错

    def is_reachable(self, x: float, y: float) -> bool:
        """检查关节限位下工具中心能否以桌面接近姿态到达指定点。"""
        # 沿用初始末端俯仰和横滚，偏航随基座指向目标的方位转到切向。
        angle = atan2(y - self._base_xy[1], x - self._base_xy[0]) + pi / 2  # 计算目标相对基座的方位角并加 90°
        yaw = torch.as_tensor(angle, device=self.device, dtype=torch.float32)  # 转为张量
        quat = quat_mul_wxyz_torch(yaw_quat_wxyz_torch(yaw), self._eef_home_quat)  # 在初始姿态上叠加偏航
        _, error = self.robot.arm_ent.inverse_kinematics(  # 求解逆运动学并返回残差
            self._ik_link,  # 目标为末端连杆
            pos=[float(x), float(y), self.approach_z],  # 目标位置（接近高度）
            quat=quat,  # 目标姿态
            local_point=self._tcp_in_eef,  # TCP 在末端坐标系的偏移
            init_qpos=self._ik_home,  # 初始关节角
            max_samples=1,  # 最多采样 1 次
            max_solver_iters=65,  # 求解器最多迭代 65 次
            pos_tol=IK_POSITION_TOLERANCE,  # 位置容差
            rot_tol=IK_ROTATION_TOLERANCE,  # 旋转容差
            return_error=True,  # 返回残差
        )
        return bool(  # 返回是否同时满足位置和旋转容差
            torch.linalg.vector_norm(error[:3]) <= IK_POSITION_TOLERANCE  # 位置误差达标
            and torch.linalg.vector_norm(error[3:]) <= IK_ROTATION_TOLERANCE  # 旋转误差达标
        )

    def _on_episode_start(self, envs_idx) -> None:
        if self.sampling_area is None:  # 首次回合时还未测量工作空间
            self.robot.reset()  # 重置机器人到初始位形
            self._measure_workspace()  # 测量工作空间
        positions = sample_objects(  # 采样九件物体的桌面位置
            self._rng, self.sampling_area, self.is_reachable, target_extents=self.target_extents,  # 传入随机源、采样区与可达判断
            instances_per_class=self.instances_per_class,  # 每类实例数
        )
        for index, (entity, (x, y)) in enumerate(zip(self.objects, positions, strict=True)):  # 遍历物体及其位置
            spec = CLASSES[index // self.instances_per_class]  # 确定该物体所属类别
            height = self.table_z + spec.height / 2 + 0.001  # 物体中心高度 = 桌面 + 半高 + 微升
            entity.set_pos((float(x), float(y), height))  # 放置物体
        for entity, (x, y) in zip(self.targets, TARGET_XY):  # 遍历放置区及其坐标
            height = self.table_z + TARGET_LIFT + TARGET_THICKNESS / 2  # 放置区中心高度
            entity.set_pos((float(x), float(y), height))  # 放置放置区

    def reference_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """返回刚体中心和色块表面中心，用于与视觉结果比较。"""
        objects = np.stack([item.get_pos().cpu().numpy() for item in self.objects])  # 收集所有物体中心
        targets = np.stack([item.get_pos().cpu().numpy() for item in self.targets])  # 收集所有放置区中心
        targets[:, 2] += TARGET_THICKNESS / 2  # 放置区中心上移半厚度得到表面高度
        return objects, targets  # 返回物体与放置区位置


@register_env("sorting_pick_place")  # 注册为 sorting_pick_place 环境
class SortingPickPlaceEnv(SortingDemoEnv):
    """在同一桌面依次分类九件物体，每类色块容纳三件。"""

    target_extents = THREE_OBJECT_EXTENTS  # 三物体放置区尺寸
    instances_per_class = 3  # 每类三件
    episode_horizon = 10000  # 长回合上限

    def _on_episode_start(self, envs_idx) -> None:
        super()._on_episode_start(envs_idx)  # 先调用基类完成布局
        # 为球体增加轻微滚动阻尼，长回合内仍允许抓取、滚动和自由落体。
        count = self.instances_per_class  # 每类实例数 3
        for entity in self.objects[count:2 * count]:  # 仅取第二类（球体）的实例
            entity.set_dofs_damping((0.04, 0.04, 0.0, 0.00045, 0.00045, 0.00045))  # 设置平移/旋转阻尼


@register_env("sorting_shape_color")  # 注册为 sorting_shape_color 环境
class SortingShapeColorEnv(SortingDemoEnv):  # 形状大区 + 颜色深浅排序的分类场景
    """3 种形状 × 3 件随机颜色共 9 件；大区按形状，区内按颜色深浅从正 Y 端到负 Y 端（画面右→左）排列。"""  # 类文档字符串

    shape_color = True  # 标记该环境启用了形状/颜色解耦
    rl_enabled = False  # 是否启用 RL 奖励/终止（由 skrl 包装器打开，demo 默认关闭）
    instances_per_class = INSTANCES_PER_SHAPE  # 每个形状的实例数 = 3
    target_extents = (0.065, 0.125)  # 放置区校验尺寸（对应槽位范围，视觉大区可更大）
    episode_horizon = 10000  # 长回合上限

    ZONE_COLOR = (0.82, 0.82, 0.82)  # 大区底板颜色（中性灰）
    MARKER_COLOR = (0.98, 0.98, 0.98)  # 槽位标记颜色（白）
    ZONE_HALF = 0.125  # 方形/圆形大区半尺寸
    RING_OUTER = 0.125  # 圆环外半径
    RING_INNER = 0.098  # 圆环内半径
    RING_SEGMENTS = 24  # 圆环分段数
    MARKER_RADIUS = 0.008  # 槽位标记半径（位于圆环内孔）

    def _setup_scene(self) -> None:  # 构建物体、形状大区与槽位标记
        self.objects = []  # 物体实体列表
        self.object_shades = []  # 每个物体的亮度档位（0~1）
        rng = np.random.default_rng(0)  # 固定配色随机源，保证跨运行可复现
        shapes = (  # 形状构造器与 SHAPES 顺序一致
            lambda size: gs.morphs.Box(size=size),  # 立方体
            lambda size: gs.morphs.Sphere(radius=size[0]),  # 球体
            lambda size: gs.morphs.Cylinder(radius=size[0], height=size[1]),  # 圆柱体
        )
        for shape_id in range(len(SHAPES)):  # 遍历形状
            levels = list(SHADE_LEVELS)  # 三档深浅
            rng.shuffle(levels)  # 随机分配给该形状的 3 件
            for instance in range(self.instances_per_class):  # 遍历实例
                spec = SHAPES[shape_id]  # 几何参数
                hue = float(rng.uniform(0.0, 1.0))  # 随机色相
                sat = float(rng.uniform(0.6, 0.9))  # 随机饱和度
                val = float(levels[instance])  # 固定三档之一
                rgb = colorsys.hsv_to_rgb(hue, sat, val)  # HSV→RGB
                self.objects.append(  # 添加物体
                    self.scene.add_entity(  # 刚体实体
                        shapes[shape_id](spec.size),  # 按形状生成几何
                        material=gs.materials.Rigid(),  # 刚体材质
                        surface=gs.surfaces.Default(color=rgb),  # 随机颜色
                    )
                )
                self.object_shades.append(val)  # 记录亮度档位

        self.zone_plates = []  # 三个形状大区底板
        self.zone_plates.append(  # 立方体大区：正方形
            self.scene.add_entity(
                gs.morphs.Box(size=(2 * self.ZONE_HALF, 2 * self.ZONE_HALF, TARGET_THICKNESS), fixed=True, collision=False),
                surface=gs.surfaces.Default(color=self.ZONE_COLOR),
            )
        )
        self.zone_plates.append(  # 球体大区：圆形
            self.scene.add_entity(
                gs.morphs.Cylinder(radius=self.ZONE_HALF, height=TARGET_THICKNESS, fixed=True, collision=False),
                surface=gs.surfaces.Default(color=self.ZONE_COLOR),
            )
        )
        self.ring_segments = []  # 圆柱体大区：圆环（分段盒体近似）
        mid_radius = (self.RING_OUTER + self.RING_INNER) / 2.0  # 圆环中线半径
        segment_length = 2.0 * np.pi * mid_radius / self.RING_SEGMENTS * 1.08  # 每段长度（略重叠）
        ring_width = self.RING_OUTER - self.RING_INNER  # 环宽
        for index in range(self.RING_SEGMENTS):  # 逐段创建
            angle = 2.0 * np.pi * index / self.RING_SEGMENTS  # 分段角度
            self.ring_segments.append(
                self.scene.add_entity(
                    gs.morphs.Box(size=(segment_length, ring_width, TARGET_THICKNESS), euler=(0.0, 0.0, angle), fixed=True, collision=False),
                    surface=gs.surfaces.Default(color=self.ZONE_COLOR),
                )
            )

        self.targets = [  # 9 个逻辑槽位（不可见，仅用于放置判定）
            self.scene.add_entity(
                gs.morphs.Cylinder(
                    radius=self.MARKER_RADIUS, height=0.002,
                    fixed=True, collision=True, visualization=False,  # 不渲染，仅作逻辑锚点
                ),
                surface=gs.surfaces.Default(color=self.MARKER_COLOR),
            )
            for _ in range(len(SHAPES) * self.instances_per_class)
        ]

    def _on_episode_start(self, envs_idx) -> None:  # 每次回合开始布置物体
        if self.sampling_area is None:  # 首次回合
            self.robot.reset()  # 复位机器人
            self._measure_workspace()  # 测量工作空间
        positions = sample_shape_color_objects(  # 采样全部组合位置
            self._rng, self.sampling_area, self.is_reachable,  # 随机源、区域与可达判断
            target_extents=self.target_extents,  # 放置区净空尺寸
            colors_per_shape=self.instances_per_class,  # 每个形状的实例数
        )
        for index, (entity, (x, y)) in enumerate(zip(self.objects, positions, strict=True)):  # 遍历实体与位置
            shape_id = index // self.instances_per_class  # 形状编号（形状优先排列）
            spec = SHAPES[shape_id]  # 取几何参数
            height = self.table_z + spec.height / 2 + 0.001  # 中心高度
            entity.set_pos((float(x), float(y), height))  # 放置物体

        zone_z = self.table_z + TARGET_LIFT + TARGET_THICKNESS / 2  # 大区底板中心高度
        self.zone_plates[0].set_pos((TARGET_XY[0][0], TARGET_XY[0][1], zone_z))  # 正方形区
        self.zone_plates[1].set_pos((TARGET_XY[1][0], TARGET_XY[1][1], zone_z))  # 圆形区
        mid_radius = (self.RING_OUTER + self.RING_INNER) / 2.0  # 圆环中线半径
        for index, segment in enumerate(self.ring_segments):  # 布置圆环段
            angle = 2.0 * np.pi * index / self.RING_SEGMENTS  # 分段角度
            segment.set_pos((
                TARGET_XY[2][0] + mid_radius * np.cos(angle),  # x
                TARGET_XY[2][1] + mid_radius * np.sin(angle),  # y
                zone_z,  # z
            ))

        slot_z = self.table_z - 0.03  # 槽位锚点放到桌面以下，不参与可见/碰撞
        slot_index = 0  # 槽位实体索引
        for center in TARGET_XY:  # 遍历三个形状区
            for (x, y, _) in placement_slots(  # 从正 Y 端到负 Y 端 3 个槽位（画面右→左）
                np.array((center[0], center[1], 0.0), dtype=float), instances=self.instances_per_class
            )[::-1]:
                self.targets[slot_index].set_pos((float(x), float(y), slot_z))  # 放置槽位标记
                slot_index += 1  # 索引递增
        count = self.instances_per_class  # 每个形状的实例数
        for entity in self.objects[count:2 * count]:  # 球体（第二个形状）
            entity.set_dofs_damping((0.04, 0.04, 0.0, 0.00045, 0.00045, 0.00045))  # 滚动阻尼
        self.object_slots = [0] * len(self.objects)  # 每个物体按亮度排序后的槽位
        for shape_id in range(len(SHAPES)):  # 遍历形状
            base = shape_id * self.instances_per_class  # 该形状在实体列表中的起点
            order = sorted(  # 亮度从低到高（最深→最浅）
                range(base, base + self.instances_per_class),  # 该形状的 3 个实例
                key=lambda index: self.object_shades[index],  # 深→浅
            )
            for slot, index in enumerate(order):  # 分配槽位
                self.object_slots[index] = slot  # 记录
        self._prev_placed = 0  # RL：上一时刻已放置件数
        self._prev_lifted = 0  # RL：上一时刻已抬起件数
        self._success_bonus_given = False  # RL：终场奖励是否已发放

    # ---- 强化学习接口：奖励 / 成功 / 失败 / 信息 ----
    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # RL 额外低维观测
        return {  # 返回额外观测
            "sorting_object_pos": torch.stack([entity.get_pos() for entity in self.objects]),  # 6 件物体世界坐标
            "sorting_target_pos": torch.stack([target.get_pos() for target in self.targets]),  # 6 个颜色槽中心
        }  # 结束额外观测
    def _coarse_placed(self) -> list[bool]:  # 用位置/速度/边界做廉价放置判定
        flags = []  # 每个物体的粗判定
        for index, entity in enumerate(self.objects):  # 遍历物体
            shape_id = index // self.instances_per_class  # 形状
            target = self.targets[shape_id * self.instances_per_class + self.object_slots[index]]  # 对应深浅槽
            bounds = entity.get_AABB().cpu().numpy()  # 物体包围盒
            velocity = entity.get_vel().cpu().numpy()  # 物体速度
            center = target.get_pos().cpu().numpy()[:2]  # 颜色槽中心
            flags.append(  # 复用放置几何判定（暂不查接触）
                placed_in_zone(bounds, velocity, 0, center, SLOT_EXTENTS, self.table_z)
            )
        return flags  # 返回粗判定结果

    def _compute_reward(self, _obs) -> torch.Tensor:  # 分阶段奖励
        if not self.rl_enabled:  # 非 RL 模式（演示脚本）
            return torch.zeros(self.n_envs, dtype=torch.float32, device=self.device)  # 返回零奖励
        placed = self._coarse_placed()  # 当前已放置件数
        count = sum(placed)  # 已放置件数
        lifted = sum(  # 已抬起的物体数
            float(entity.get_pos()[2]) - self.table_z > 0.05  # 高于桌面 5cm
            for entity in self.objects  # 遍历物体
        )
        reward = 2.0 * (count - self._prev_placed)  # 新放置一件 +2
        reward += 0.2 * max(0, lifted - self._prev_lifted)  # 新抬起一件 +0.2
        reward -= 0.002  # 每步时间惩罚
        # 稠密引导：手离最近未放置物体越近，分越高
        ee = _obs["state"]["manipulator"]["eef_pos"].detach().cpu().numpy().reshape(-1)[:3]
        nearest = 9.9
        for index, entity in enumerate(self.objects):
            if placed[index]:
                continue
            pos = entity.get_pos().cpu().numpy()[:3]
            nearest = min(nearest, float(np.linalg.norm(ee - pos)))
        reward -= 0.02 * min(nearest, 1.0)
        self._prev_placed = count  # 更新已放置件数
        self._prev_lifted = max(self._prev_lifted, lifted)  # 更新已抬起件数
        if count == len(self.objects) and not self._success_bonus_given:  # 全部放置完成
            reward += 5.0  # 终场奖励
            self._success_bonus_given = True  # 只发一次
        return torch.tensor([reward], dtype=torch.float32, device=self.device)  # 返回奖励张量

    def _is_success(self, _obs) -> torch.Tensor:  # 成功判定：全部放入正确颜色槽且已松手
        if not self.rl_enabled:  # 非 RL 模式不触发终止
            return torch.tensor([False], dtype=torch.bool, device=self.device)  # 返回未成功
        if not all(self._coarse_placed()):  # 粗判定未全过
            return torch.tensor([False], dtype=torch.bool, device=self.device)  # 直接失败
        strict = []  # 严格判定
        for index, entity in enumerate(self.objects):  # 逐件检查
            shape_id = index // self.instances_per_class  # 形状
            target = self.targets[shape_id * self.instances_per_class + self.object_slots[index]]  # 对应深浅槽
            bounds = entity.get_AABB().cpu().numpy()  # 包围盒
            velocity = entity.get_vel().cpu().numpy()  # 速度
            contacts = grasp_contacts(self.robot.hand_ent, entity)  # 接触位掩码
            center = target.get_pos().cpu().numpy()[:2]  # 槽中心
            strict.append(placed_in_zone(bounds, velocity, contacts, center, SLOT_EXTENTS, self.table_z))  # 严格判定
        return torch.tensor([all(strict)], dtype=torch.bool, device=self.device)  # 返回是否成功

    def _is_failure(self, _obs) -> torch.Tensor:  # 失败判定：不再因物体掉落提前终止
        if not self.rl_enabled:  # 非 RL 模式不触发终止
            return torch.tensor([False], dtype=torch.bool, device=self.device)  # 返回未失败
        return torch.tensor([False], dtype=torch.bool, device=self.device)  # 始终不终止

    def _get_info(self, _obs) -> dict:  # 训练监控信息
        placed = self._coarse_placed()  # 当前放置状态
        return {  # 返回信息字典
            "episode": {"step": self._t, "horizon": self.horizon},  # 回合进度
            "sorting": {"placed": sum(placed), "total": len(self.objects),  # 放置计数
                        "lifted": sum(float(e.get_pos()[2]) - self.table_z > 0.05 for e in self.objects)},  # 抬起计数
        }  # 结束信息字典
