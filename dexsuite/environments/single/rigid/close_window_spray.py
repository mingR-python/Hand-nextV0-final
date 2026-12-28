"""Single-arm window environment.

A double-hung window (Artiverse asset) stands on the table facing the robot with its lower sash
raised half a metre and the latch turned. The robot pushes the sash shut by its lift rail (a bar on the
front of the sash's bottom rail, world z ~0.58 when raised), then picks the trigger spray bottle from
the side and sprays onto the closed lower pane. Spray that hits the glass is drawn into
a texture attached to the sash.
"""
# 模块文档字符串：单臂关窗喷洗环境。双悬窗立于桌面面向机器人，下扇抬高半米且插销已转；机器人先推下扇升降轨将其关严，
# 再从侧面拿起扳机喷壶对已关闭的下扇玻璃喷射，命中玻璃的喷雾会绘制到附着在扇上的纹理中

from __future__ import annotations  # 启用延迟注解求值

import math  # 数学函数库（弧度换算、isfinite 等）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资产文件路径
from dexsuite.utils.articulation_utils import joint_q, quat_rotate_wxyz, set_joint_dynamics, set_joint_q  # 关节工具：读角度、四元数旋转、设关节动力学、设关节角
from dexsuite.utils.paint_canvas import PaintCanvas  # 可喷射绘制的画布（玻璃纹理）
from dexsuite.utils.circular_spray import CircularSprayProgress, PaneSprayProgress, spray_axis_uv  # 喷射进度追踪与轴向 UV 计算
from dexsuite.utils.randomizers import YawRandomizer, sample_around_point_xy  # 偏航随机器与平面随机采样

SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 2  # 每步子步数
HORIZON = 900  # 回合最大步数

TABLE_Z = -0.006  # 桌面高度（竞技场使桌面顶部略低于 z=0）
NOSLIP_ITERATIONS = 5  # 无滑移迭代次数（增强静摩擦求解）

# Window (frame origin at mid-height; -y of the asset = front, yawed to face the robot at -x)
# 窗户说明：框架原点在中间高度，资产 -y 为正面，经偏航后朝向机器人所在 -x 方向
WINDOW_POS = (0.85, 0.0, TABLE_Z + 0.60)  # 窗户位置（正面 x 0.82；升降轨约 0.79 为 Franka 下压可及的最远边）
WINDOW_YAW_DEG = -90.0  # 窗户偏航角（度）
SASH_JOINT = "joint_2_to_4"  # 下扇滑动关节名
SASH_LINK = "link_2_panel"  # 下扇面板连杆名
LATCH_JOINT = "joint_1_to_2"  # 插销关节名
SASH_START = 0.50  # 下扇初始抬高量（米）
LATCH_START = 1.445  # 插销初始转角（弧度）
SASH_MAX = 0.5356  # 下扇最大行程（米）
SASH_CLOSED = 0.02  # 判定关严的下扇阈值（米）

# Glass canvas on the lower sash (sash-link frame): pane x +-0.3488, z [-0.5124, -0.0047], front face y -0.0146
# 下扇玻璃画布说明（扇连杆坐标系）：窗格 x 范围 ±0.3488，z 范围 [-0.5124, -0.0047]，正面 y -0.0146
PANE_SIZE = (0.6976, 0.5077)  # 玻璃画布尺寸（宽 x 高，米）
PANE_RES = (384, 512)  # 画布分辨率（像素）
PANE_LOCAL_POS = (0.0, -0.016, -0.2586)  # 画布局部位置
PANE_LOCAL_QUAT = (0.7071068, 0.7071068, 0.0, 0.0)  # 画布局部姿态（把画布 +z 转到扇 -y）
GLASS_RGB = (70, 95, 120)  # 玻璃底色 RGB
MIST_RGB = (255, 255, 255)  # 水雾颜色（白色）

# Spray bottle (upright; the asset is 25 cm tall, loaded at BOTTLE_SCALE -> 20 cm)
# 喷壶说明：竖直放置，资产高 25 厘米，按 BOTTLE_SCALE 缩放后约 20 厘米
BOTTLE_SCALE = 0.8  # 喷壶缩放比例
BOTTLE_XY = (0.40, -0.30)  # 喷壶桌面中心坐标
BOTTLE_BAND_XY = (0.10, 0.10)  # 喷壶采样带宽 ±10 厘米
BOTTLE_Z = TABLE_Z + 0.1255 * BOTTLE_SCALE  # 喷壶高度（米）
BOTTLE_YAW_DEG = 152.5  # 喷壶偏航角（喷嘴朝向 +x 即窗户）
BOTTLE_YAW_JITTER_DEG = 15.0  # 喷壶偏航抖动幅度（度）
# The URDF container is 0.9 kg (about 1 kg with the head); a full household trigger sprayer is ~0.45 kg.
# 注释：URDF 容器 0.9 kg（含喷头约 1 kg）；家用满装扳机喷壶约 0.45 kg
BOTTLE_BODY_MASS_KG = 0.375  # 瓶身质量（千克，下调以接近真实喷壶）
TRIGGER_JOINT = "joint_2_to_3"  # 扳机关节名
TRIGGER_TRAVEL = 0.3927  # 扳机总行程（弧度）
TRIGGER_STIFFNESS = 0.2  # 扳机回位弹簧刚度（N m / rad，指尖约 2 N 触发喷雾）
# A grippy body keeps a palm wrap from rocking during carry. The trigger and index pad
# are slick: the pad must slide along the blade as the trigger swings about its
# pivot (pair friction is the max of the two geoms, so both are set).
# 注释：高摩擦瓶身防止搬运时手掌包裹晃动；扳机与食指指垫需低摩擦，因扳机绕轴摆动时指垫须沿叶片滑动（配对摩擦取两几何体最大值，故两者都设置）
BOTTLE_BODY_FRICTION = 3.0  # 瓶身摩擦系数
TRIGGER_FRICTION = 0.3  # 扳机摩擦系数
NOZZLE_LOCAL = tuple(BOTTLE_SCALE * v for v in (-0.0358, -0.0182, 0.1182))  # 喷嘴局部位置（容器基础连杆坐标系，乘缩放）
SPRAY_DIR_LOCAL = (-0.887, -0.462, 0.0)  # 喷射方向局部向量

# Spray model
# 喷雾模型参数
PULL_ON_FRAC = 0.7  # 扳机拉下比例阈值（达到即开启喷雾）
CONE_HALF_ANGLE = math.radians(10.0)  # 喷射锥半角（弧度）
RAYS_PER_STEP = 24  # 每步喷射光线数
SPRAY_NEAR = 0.05  # 喷射近裁剪距离（米）
SPRAY_FAR = 0.5  # 喷射远裁剪距离（米）
SPLAT_RADIUS = 0.02  # 单次喷射溅斑半径（米）
SPLAT_STRENGTH = 0.5  # 单次喷射强度

# User-requested nozzle-to-glass range; tolerate1cm of native tracking error.
# 注释：用户要求的喷嘴到玻璃距离范围，容忍 1 厘米跟踪误差
PANE_SPRAY_DISTANCE_MIN = 0.15  # 有效喷射最小距离（米）
PANE_SPRAY_DISTANCE_MAX = 0.35  # 有效喷射最大距离（米）
PANE_SPRAY_DISTANCE_TOLERANCE = 0.01  # 距离容差（米）

# Historical circle diagnostics are retained for compatibility, not success.
# 注释：历史圆形诊断保留用于兼容，不用于成功判定
CIRCLE_RADIUS_MIN = 0.07  # 圆形诊断最小半径（米）
CIRCLE_RADIUS_MAX = 0.14  # 圆形诊断最大半径（米）
CIRCLE_SECTORS = 24  # 圆形扇形分区数
CIRCLE_REQUIRED_SECTORS = 22  # 要求命中的扇形数


@register_env("close_window_spray")  # 注册名为 close_window_spray 的环境
class CloseWindowSprayEnv(BaseEnv):  # 关窗喷洗环境类
    """Lower the sash, then actually spray the glass with the trigger bottle."""
    # 类文档字符串：先放下扇，再用扳机喷壶实际喷射玻璃

    VIEWER_SHADOWS = False  # 关闭交互视口阴影

    def __init__(self, *, robot, cameras, sim, render_mode: str | None, seed: int | None = None, **scene_kw):  # 构造函数
        if int(sim.n_envs) != 1:  # 该任务共享一块纹理，仅支持单环境
            raise ValueError("close_window_spray paints one shared texture; it supports n_envs=1 only")  # 多环境则报错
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
        self.window = self.scene.add_entity(  # 添加窗户实体
            gs.morphs.URDF(  # 用 URDF 描述窗户
                file=str(get_object_path("task/window")),  # 窗户资产文件
                fixed=True,  # 固定底座
                pos=WINDOW_POS,  # 初始位置
                euler=(0.0, 0.0, WINDOW_YAW_DEG),  # 初始欧拉角（含偏航）
                default_armature=1e-3,  # 默认电枢阻尼
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self.canvas = PaintCanvas(  # 创建玻璃画布
            self.scene,  # 场景
            size=PANE_SIZE,  # 画布尺寸
            res=PANE_RES,  # 分辨率
            base_rgb=GLASS_RGB,  # 底色
            paint_rgb=MIST_RGB,  # 水雾颜色
            pos=PANE_LOCAL_POS,  # 局部位置
            quat=PANE_LOCAL_QUAT,  # 局部姿态
            attach_to=self.window,  # 附着到窗户实体
            parent_link_name=SASH_LINK,  # 附着到扇连杆
        )
        self.bottle = self.scene.add_entity(  # 添加喷壶实体
            gs.morphs.URDF(  # 用 URDF 描述喷壶
                file=str(get_object_path("tools/spray_bottle_blue")),  # 喷壶资产文件
                scale=BOTTLE_SCALE,  # 缩放
                fixed=False,  # 可自由运动
                pos=(BOTTLE_XY[0], BOTTLE_XY[1], BOTTLE_Z),  # 初始位置
                default_armature=1e-3,  # 默认电枢阻尼
            ),
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self._spray_active = False  # 喷雾激活标志
        self.pane_spray_progress = PaneSprayProgress()  # 窗格喷雾进度追踪器
        self.circle_progress = CircularSprayProgress(  # 圆形喷雾诊断追踪器
            PANE_SIZE, radius_min=CIRCLE_RADIUS_MIN, radius_max=CIRCLE_RADIUS_MAX,  # 尺寸与半径范围
            sectors=CIRCLE_SECTORS, required_sectors=CIRCLE_REQUIRED_SECTORS,  # 扇形数与要求命中数
        )

    def _on_episode_start(self, envs_idx) -> None:  # 回合开始钩子
        set_joint_q(self.window, SASH_JOINT, SASH_START, envs_idx)  # 设置下扇初始抬高
        set_joint_q(self.window, LATCH_JOINT, LATCH_START, envs_idx)  # 设置插销初始转角
        pos = sample_around_point_xy(BOTTLE_XY, band_xy=BOTTLE_BAND_XY, z=BOTTLE_Z, env_idx=envs_idx)  # 在喷壶点附近采样位置
        yaw0, jitter = math.radians(BOTTLE_YAW_DEG), math.radians(BOTTLE_YAW_JITTER_DEG)  # 将偏航角与抖动转为弧度
        self.bottle.set_pos(pos, envs_idx=envs_idx)  # 设置喷壶位置
        self.bottle.set_quat(YawRandomizer(yaw_range=(yaw0 - jitter, yaw0 + jitter)).quat(env_idx=envs_idx), envs_idx=envs_idx)  # 在偏航范围内随机设置喷壶姿态
        set_joint_q(self.bottle, TRIGGER_JOINT, 0.0, envs_idx)  # 复位扳机角度
        set_joint_dynamics(self.bottle, TRIGGER_JOINT, stiffness=TRIGGER_STIFFNESS)  # 设置扳机回位刚度
        self.bottle.get_link("link_1_container").set_mass(BOTTLE_BODY_MASS_KG)  # 设置瓶身质量
        for geom in self.bottle.get_link("link_1_container").geoms:  # 遍历瓶身几何体
            geom.set_friction(BOTTLE_BODY_FRICTION)  # 设置瓶身摩擦
        for geom in self.bottle.get_link("link_2_handle").geoms:  # 遍历把手几何体
            geom.set_friction(TRIGGER_FRICTION)  # 设置把手摩擦
        hand = getattr(self.robot, "hand_ent", None)  # 获取灵巧手实体
        for link in getattr(hand, "links", ()):  # 遍历手的连杆
            if "index" in link.name and link.name.endswith("_DP"):  # 找到食指远指节
                for geom in link.geoms:  # 遍历该指节几何体
                    geom.set_friction(TRIGGER_FRICTION)  # 设置低摩擦便于滑动
        self.canvas.reset()  # 重置画布
        self._spray_active = False  # 复位喷雾标志
        self.pane_spray_progress.reset()  # 重置窗格喷雾进度
        self.circle_progress.reset()  # 重置圆形诊断进度

    def _nozzle(self) -> tuple[torch.Tensor, torch.Tensor]:  # 计算喷嘴世界位姿与喷射方向
        pos, quat = self.bottle.get_pos(), self.bottle.get_quat()  # 获取喷壶位置与姿态
        local = torch.tensor(NOZZLE_LOCAL, dtype=pos.dtype, device=pos.device).expand_as(pos)  # 喷嘴局部偏移并广播到位置形状
        dir_local = torch.tensor(SPRAY_DIR_LOCAL, dtype=pos.dtype, device=pos.device).expand_as(pos)  # 喷射局部方向并广播
        return pos + quat_rotate_wxyz(quat, local), quat_rotate_wxyz(quat, dir_local)  # 返回喷嘴世界位置与方向

    def _step(self) -> None:  # 控制步钩子
        closed = float(joint_q(self.window, SASH_JOINT).reshape(-1)[0]) <= SASH_CLOSED  # 判断下扇是否已关严
        if not closed:  # 未关严
            self.pane_spray_progress.reset()  # 重置窗格喷雾进度
            self.circle_progress.reset()  # 重置圆形诊断进度
        pull = float(joint_q(self.bottle, TRIGGER_JOINT).reshape(-1)[0]) / TRIGGER_TRAVEL  # 计算扳机拉下比例
        self._spray_active = pull >= PULL_ON_FRAC  # 达到阈值即视为喷雾激活
        if not self._spray_active:  # 未激活则直接返回
            return
        origin, direction = self._nozzle()  # 计算喷嘴原点与方向
        uv, pts = self.canvas.spray_hits(  # 计算喷射命中玻璃的 UV 与交点
            origin, direction, half_angle_rad=CONE_HALF_ANGLE, n_rays=RAYS_PER_STEP, near=SPRAY_NEAR, far=SPRAY_FAR  # 传入锥角、光线数、远近裁剪
        )
        if uv.shape[0]:  # 若有命中点
            self.canvas.splat(uv, SPLAT_RADIUS, SPLAT_STRENGTH)  # 在画布上绘制溅斑
            self.canvas.upload(pts)  # 上传交点更新纹理
        pane_pos, pane_rotation = self.canvas.pose()  # 获取画布世界位姿
        axis_uv = spray_axis_uv(  # 计算喷雾轴线在画布上的 UV
            origin.detach().cpu().numpy(), direction.detach().cpu().numpy(),  # 喷嘴原点与方向（转 numpy）
            pane_pos, pane_rotation, PANE_SIZE, near=SPRAY_NEAR, far=SPRAY_FAR,  # 画布位姿、尺寸与裁剪距离
        )
        self.circle_progress.update(closed=closed, active=self._spray_active, axis_uv=axis_uv, hit_uv=uv)  # 更新圆形诊断
        nozzle_depth = float((origin.detach().cpu().numpy().reshape(3)-pane_pos) @ pane_rotation[:, 2])  # 计算喷嘴到窗格的垂直深度
        if not math.isfinite(nozzle_depth):  # 深度非有限值
            raise ValueError("Nonfinite measured nozzle-to-pane distance")  # 报错
        at_distance = (PANE_SPRAY_DISTANCE_MIN-PANE_SPRAY_DISTANCE_TOLERANCE <= nozzle_depth  # 深度不小于最小距离减容差
                       <= PANE_SPRAY_DISTANCE_MAX+PANE_SPRAY_DISTANCE_TOLERANCE)  # 且不大于最大距离加容差
        self.pane_spray_progress.update(closed=closed, active=self._spray_active and at_distance, hit_uv=uv)  # 更新窗格喷雾进度

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测钩子
        sash_q = joint_q(self.window, SASH_JOINT)  # 下扇角度
        trigger_q = joint_q(self.bottle, TRIGGER_JOINT)  # 扳机角度
        nozzle_pos, nozzle_dir = self._nozzle()  # 喷嘴位置与方向
        pane_pos, pane_quat = self.canvas.entity.get_pos(), self.canvas.entity.get_quat()  # 画布实体位置与姿态
        normal_local = torch.tensor([0.0, 0.0, 1.0], dtype=pane_pos.dtype, device=pane_pos.device).expand_as(pane_pos)  # 局部法向量（z 轴）
        return {  # 返回额外观测字典
            "sash_q": sash_q,  # 下扇角度
            "sash_frac": (sash_q / SASH_MAX).clamp(0.0, 1.0),  # 下扇关闭比例（0~1）
            "sash_closed": (sash_q <= SASH_CLOSED).to(torch.float32),  # 下扇是否关严（浮点）
            "latch_q": joint_q(self.window, LATCH_JOINT),  # 插销角度
            "sash_pos": self.window.get_link(SASH_LINK).get_pos(),  # 下扇连杆位置
            "bottle_pos": self.bottle.get_pos(),  # 喷壶位置
            "bottle_quat": self.bottle.get_quat(),  # 喷壶姿态
            "bottle_vel": self.bottle.get_vel(),  # 喷壶速度
            "trigger_q": trigger_q,  # 扳机角度
            "pull_frac": (trigger_q / TRIGGER_TRAVEL).clamp(0.0, 1.0),  # 扳机拉下比例（0~1）
            "nozzle_pos": nozzle_pos,  # 喷嘴位置
            "nozzle_dir": nozzle_dir,  # 喷嘴方向
            "spray_active": torch.full_like(trigger_q, float(self._spray_active)),  # 喷雾激活标志（本步物理前决定）
            "paint_debug_spheres": torch.full_like(trigger_q, float(self.canvas.uses_debug)),  # 画布调试球标志
            "pane_coverage": torch.full_like(trigger_q, self.canvas.coverage()),  # 窗格覆盖率
            "pane_spray_steps": torch.full_like(trigger_q, float(self.pane_spray_progress.steps)),  # 窗格喷射步数
            "pane_spray_complete": torch.full_like(trigger_q, float(self.pane_spray_progress.success)),  # 窗格喷射完成标志
            "circle_sector_coverage": torch.full_like(trigger_q, self.circle_progress.coverage),  # 圆形扇形覆盖率
            "circle_spray_steps": torch.full_like(trigger_q, float(self.circle_progress.steps)),  # 圆形喷射步数
            "circle_complete": torch.full_like(trigger_q, float(self.circle_progress.success)),  # 圆形完成标志
            "pane_center": pane_pos,  # 窗格中心
            "pane_normal": quat_rotate_wxyz(pane_quat, normal_local),  # 窗格世界法向量
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        other = obs["state"]["other"]  # 取额外观测
        closed = other["sash_q"][..., 0] <= SASH_CLOSED  # 下扇关严
        sprayed = other["pane_spray_complete"][..., 0] > .5  # 喷雾完成
        return closed & sprayed  # 关严且喷完即成功

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定钩子
        return obs["state"]["other"]["bottle_pos"][..., 2] < TABLE_Z - 0.1  # 喷壶掉下桌面即失败
