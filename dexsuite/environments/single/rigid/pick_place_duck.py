"""Single-arm rubber duck pick-and-place rigid environment.

A 9 cm, 40 g rubber duck (task/duck, built by scripts/assets/make_duck.py) stands upright on the table with a uniform
random heading; it and a bowl (kitchen/bowl at 1.7x) are each placed anywhere in the spawn box with at least 20 cm of
clear table between the duck and the bowl's rim (centres 38-60 cm apart), the bowl on any side. The robot must put the duck in the bowl.
The intended grasp is a three-finger pinch on the duck's head from above: thumb on one cheek, index and middle on the
other, palm clear of the body (HEAD_LOCAL is the head centre in the duck frame; obs other.duck_head_pos is it in
the world). Success: the duck rests inside the bowl (COM within BOWL_INNER_R - XY_MARGIN of the bowl axis, lowest
point within FLOOR_TOL of the cavity floor), still and not touching the hand, for REST_FRAMES consecutive control
ticks; any orientation counts. Failure: the duck falls off the table.
"""
# 模块文档字符串：单臂橡皮鸭抓放刚体环境。9 厘米 40 克橡皮鸭随机朝向立于桌面，与碗各自随机分布在生成盒内、
# 鸭与碗缘间至少 20 厘米净空（中心距 38-60 厘米）。机器人需把鸭放进碗。预期抓取为三指从上方捏鸭头：
# 拇指在一侧脸颊，食指与中指在另一侧，手掌避开身体。成功判定：鸭在碗内静止且不接触手连续 REST_FRAMES 个控制步；
# 失败：鸭掉下桌面

from __future__ import annotations  # 启用延迟注解求值

import math  # 数学函数库（弧度换算等）

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资产文件路径
from dexsuite.utils.randomizers import YawRandomizer, sample_around_point_xy  # 偏航随机器与平面随机采样

SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 2  # 每步子步数
HORIZON = 500  # 回合最大步数（20 Hz 下 25 秒）
NOSLIP_ITERATIONS = 5  # 无滑移迭代次数
TABLE_Z = -0.006  # 桌面高度

# Bowl: kitchen/bowl at 1.7 (as pick_place_fruit), placed per episode (SPAWN_*). bowl.xml body sits 0.05 above the entity origin (scaled);
# collision hulls span z -0.0395 .. +0.0385 around the body, cavity floor (collision) at -0.02055 on the axis,
# smallest collision inner radius at the rim 0.0613 (all native units).
# 碗说明：kitchen/bowl 按 1.7 缩放，每回合随机放置。bowl.xml 主体位于实体原点上方 0.05（缩放后）；碰撞壳 z 范围 -0.0395~+0.0385，
# 空腔底部（碰撞面）在轴上 -0.02055，边缘最小碰撞内半径 0.0613（均为原始单位）
BOWL_PATH = "kitchen/bowl"  # 碗资产路径
BOWL_SCALE = 1.7  # 碗缩放比例
BOWL_Z = TABLE_Z + (0.0395 - 0.05) * BOWL_SCALE  # 碗实体 z：碰撞底贴桌面
BOWL_RIM_DZ = (0.05 + 0.03854) * BOWL_SCALE  # 实体 z 到碗缘顶部的高度差
BOWL_FLOOR_DZ = (0.05 - 0.02055) * BOWL_SCALE  # 实体 z 到轴上碰撞底部的高度差
BOWL_INNER_R = 0.0613 * BOWL_SCALE  # 最窄碰撞开口半径（0.1042）
BOWL_OUTER_R = 0.0781 * BOWL_SCALE  # 碰撞外半径（仅用于生成间距计算）
BOWL_XY = (0.50, 0.20)  # 碗的构建期位置（回合内会被采样覆盖）
BOWL_BAND_XY = (0.03, 0.03)  # 碗采样带宽

# Duck: task/duck (duck.xml). Frame x = beak, y = left, z = up, origin = COM. 9.0 x 6.9 x 7.55 cm, 40 g.
# 鸭说明：task/duck（duck.xml）。坐标系 x=喙、y=左、z=上，原点为质心。尺寸 9.0 x 6.9 x 7.55 厘米，40 克
DUCK_PATH = "task/duck"  # 鸭资产路径
DUCK_COM_HEIGHT = 0.0311  # 直立时质心相对最低碰撞点的高度（米）
DUCK_XY_RADIUS = 0.0477  # 质心在 xy 平面最远碰撞距离（尾尖）
DUCK_Z = TABLE_Z + DUCK_COM_HEIGHT + 0.002  # 鸭生成高度（含 2 毫米下落余量）
DUCK_XY = (0.45, -0.21)  # 鸭构建期位置
DUCK_BAND_XY = (0.04, 0.04)  # 鸭采样带宽
DUCK_YAW_RANGE_DEG = 180.0  # 鸭朝向随机范围（度，均匀）

# Spawn: the duck and the bowl each anywhere in SPAWN_X x SPAWN_Y (centres; inside the floating
# hand's workspace and the front camera's view), the bowl SEP_MIN..SEP_MAX from the duck, so the bowl can be on any side
# of the duck. SEP_MIN: at least GAP_MIN of clear table between the duck and the bowl's rim, edge to edge
# (20 cm) = bowl outer radius + duck radius + GAP_MIN. Rejection sampling with SPAWN_TRIES candidates
# per env from the env's torch RNG (env.reset(seed) stays repeatable).
# 生成说明：鸭与碗中心各自均匀分布在 SPAWN_X x SPAWN_Y 内（在浮动手工作空间与前置相机视野内），碗距鸭 SEP_MIN..SEP_MAX。
# SEP_MIN 保证鸭与碗缘间至少 GAP_MIN 净空（20 厘米）= 碗外半径 + 鸭半径 + GAP_MIN。用拒绝采样，每环境 SPAWN_TRIES 个候选，使用环境 torch 随机数保证可复现
SPAWN_X = (0.36, 0.66)  # 生成盒 x 范围
SPAWN_Y = (-0.36, 0.36)  # 生成盒 y 范围
GAP_MIN = 0.20  # 鸭与碗缘最小净空（米）
SEP_MIN = BOWL_OUTER_R + DUCK_XY_RADIUS + GAP_MIN  # 中心距下限（0.3804）
SEP_MAX = 0.60  # 中心距上限（米）
SPAWN_TRIES = 256  # 每环境采样候选数
HEAD_LOCAL = (0.010, 0.0, 0.0214)  # 鸭头中心局部位置（最宽截面处）

# Success
# 成功判定参数
XY_MARGIN = 0.03  # 质心距碗轴允许裕量（米），有效半径 0.074
FLOOR_TOL = 0.04  # 鸭最低点距碰撞底高度容差（米）
REST_LIN_V_MAX = 0.05  # 静止线速度阈值（米/秒）
REST_ANG_V_MAX = 0.5  # 静止角速度阈值（弧度/秒）
REST_FRAMES = 5  # 静止所需连续控制步数


def _quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:  # 用四元数旋转向量
    """Rotate v (..., 3) by wxyz quaternions q (..., 4)."""
    # 函数文档字符串：用 wxyz 四元数 q (..., 4) 旋转向量 v (..., 3)
    w, xyz = q[..., :1], q[..., 1:]  # 分离实部 w 与虚部 xyz
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)  # 计算 2*xyz×v
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)  # 按旋转公式 v + w*t + xyz×t 返回


@register_env("pick_place_duck")  # 注册名为 pick_place_duck 的环境
class PickPlaceDuckEnv(BaseEnv):  # 抓放橡皮鸭环境类
    """Pick the rubber duck by the head and put it in the bowl."""
    # 类文档字符串：捏鸭头抓取并放入碗中

    def __init__(self, *, robot, cameras, sim, render_mode: str | None, seed: int | None = None, **scene_kw):  # 构造函数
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
        self.bowl = self.scene.add_entity(  # 添加碗实体
            gs.morphs.MJCF(  # 用 MJCF 描述碗
                file=str(get_object_path(BOWL_PATH)),  # 碗资产文件
                scale=BOWL_SCALE,  # 缩放
                pos=(BOWL_XY[0], BOWL_XY[1], BOWL_Z),  # 初始位置
                decimate=False,  # 不简化网格
                batch_fixed_verts=True,  # 批量复位时按环境更新固定体位姿
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Plastic(color=(0.95, 0.95, 0.95), roughness=0.35, metallic=0.0, ior=1.47),  # 塑料表面
        )
        self.duck = self.scene.add_entity(  # 添加鸭实体
            gs.morphs.MJCF(file=str(get_object_path(DUCK_PATH)), pos=(DUCK_XY[0], DUCK_XY[1], DUCK_Z)),  # 用 MJCF 描述鸭并指定初始位置
            material=gs.materials.Rigid(),  # 刚体材质
        )
        self._rest_ticks = torch.zeros(self.n_envs, dtype=torch.int64, device=self.device)  # 各环境静止连续计数
        self._head_local = torch.tensor(HEAD_LOCAL, dtype=torch.float32, device=self.device)  # 鸭头局部偏移张量

    def _sample_layout(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:  # 采样鸭与碗的布局
        """(n, 2) duck and bowl centres: (duck, bowl) PAIRS uniform in the spawn box, the first pair SEP_MIN..SEP_MAX
        apart (sampled jointly: with a 20 cm gap some duck positions, e.g. mid-box, have no valid bowl position)."""
        # 函数文档字符串：返回 (n,2) 的鸭与碗中心；成对联合均匀采样，第一对距离落在 SEP_MIN..SEP_MAX 内
        dev = self.device  # 记录设备
        lo = torch.tensor([SPAWN_X[0], SPAWN_Y[0]], device=dev)  # 生成盒下界
        span = torch.tensor([SPAWN_X[1] - SPAWN_X[0], SPAWN_Y[1] - SPAWN_Y[0]], device=dev)  # 生成盒跨度
        duck_c = lo + torch.rand(n, SPAWN_TRIES, 2, device=dev) * span  # 采样 n*SPAWN_TRIES 个鸭候选
        bowl_c = lo + torch.rand(n, SPAWN_TRIES, 2, device=dev) * span  # 采样 n*SPAWN_TRIES 个碗候选
        d = torch.linalg.norm(bowl_c - duck_c, dim=-1)  # 计算每对鸭碗距离
        ok = (d >= SEP_MIN) & (d <= SEP_MAX)                           # 距离是否在有效区间（约 22% 配对通过）
        first = torch.argmax(ok.to(torch.int64), dim=1)                 # 每环境取第一个有效配对索引
        rows = torch.arange(n, device=dev)  # 环境行索引
        duck, bowl = duck_c[rows, first], bowl_c[rows, first]  # 取出每环境的鸭与碗位置
        if not bool(ok.any(dim=1).all()):                               # 若某环境无有效配对（几乎不可能）
            bad = ~ok.any(dim=1)  # 标记无有效配对的环境
            duck[bad] = torch.tensor(DUCK_XY, device=dev)  # 用构建期鸭位置兜底
            bowl[bad] = torch.tensor(BOWL_XY, device=dev)  # 用构建期碗位置兜底
        return duck, bowl  # 返回鸭与碗位置

    def _on_episode_start(self, envs_idx) -> None:  # 回合开始钩子
        n = self.n_envs if envs_idx is None else len(torch.as_tensor(envs_idx).reshape(-1))  # 计算本次涉及的环境数
        duck_xy, bowl_xy = self._sample_layout(n)  # 采样布局
        z = lambda xy, h: torch.cat([xy, torch.full((xy.shape[0], 1), h, device=xy.device)], dim=-1)  # 给 xy 追加 z 高度的 lambda
        bowl_pos, duck_pos = z(bowl_xy, BOWL_Z), z(duck_xy, DUCK_Z)  # 生成碗与鸭的 3D 位置
        if self.n_envs == 1 and envs_idx is None:  # 单环境
            bowl_pos, duck_pos = bowl_pos[0], duck_pos[0]  # 去掉批次维
        self.bowl.set_pos(bowl_pos, envs_idx=envs_idx)  # 设置碗位置
        self.duck.set_pos(duck_pos, envs_idx=envs_idx, zero_velocity=True)  # 设置鸭位置并清零速度
        y = math.radians(DUCK_YAW_RANGE_DEG)  # 朝向范围转弧度
        self.duck.set_quat(YawRandomizer(yaw_range=(-y, y)).quat(env_idx=envs_idx), envs_idx=envs_idx)  # 随机设置鸭朝向
        if envs_idx is None:  # 全部环境
            self._rest_ticks.zero_()  # 清零静止计数
        else:  # 部分环境
            self._rest_ticks[torch.as_tensor(envs_idx, device=self.device).long()] = 0  # 清零指定环境静止计数

    def _duck_hand_contact(self) -> torch.Tensor:  # 检测鸭与手的接触
        c = self.duck.get_contacts(with_entity=self.robot.hand_ent)  # 获取鸭与手实体的接触
        if self.n_envs == 1:  # 单环境
            return torch.tensor([float(c["geom_a"].numel() > 0)], device=self.device)  # 有无接触转浮点
        return c["valid_mask"].any(dim=-1, keepdim=True).to(torch.float32)  # 多环境：各环境接触掩码转浮点

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:  # 额外观测钩子
        d = self.duck.get_AABB()  # 获取鸭的 AABB
        lo, hi = d[..., 0, :], d[..., 1, :]  # 解包包围盒下界与上界
        pos, quat = self.duck.get_pos(), self.duck.get_quat()  # 鸭位置与姿态
        vel, ang = self.duck.get_vel(), self.duck.get_ang()  # 鸭线速度与角速度
        bpos = self.bowl.get_pos()  # 碗位置
        one = torch.ones_like(bpos[..., :1])  # 形状占位的一列
        rim_z, floor_z, inner_r = bpos[..., 2:3] + BOWL_RIM_DZ, bpos[..., 2:3] + BOWL_FLOOR_DZ, one * BOWL_INNER_R  # 计算碗缘高度、底高度、内半径
        r_ok = inner_r - XY_MARGIN  # 有效内半径
        touch = self._duck_hand_contact().reshape(one.shape)  # 接触标志整形
        in_bowl = (torch.linalg.norm(pos[..., :2] - bpos[..., :2], dim=-1) <= r_ok[..., 0]) & (lo[..., 2] <= floor_z[..., 0] + FLOOR_TOL)  # 质心在内且最低点贴近底
        still = (torch.linalg.norm(vel, dim=-1) < REST_LIN_V_MAX) & (torch.linalg.norm(ang, dim=-1) < REST_ANG_V_MAX)  # 线/角速度都足够慢
        resting = (in_bowl & still & (touch[..., 0] < 0.5)).reshape(-1)  # 综合判定"静置于碗内"
        self._rest_ticks = torch.where(resting, self._rest_ticks + 1, torch.zeros_like(self._rest_ticks))  # 满足则计数加一，否则清零
        return {  # 返回额外观测字典
            "duck_pos": pos,  # 鸭位置
            "duck_quat": quat,  # 鸭姿态
            "duck_vel": vel,  # 鸭线速度
            "duck_ang": ang,  # 鸭角速度
            "duck_aabb_lo": lo,  # 鸭包围盒下界
            "duck_aabb_hi": hi,  # 鸭包围盒上界
            "duck_head_pos": pos + _quat_apply(quat, self._head_local.expand_as(pos)),  # 鸭头世界位置
            "bowl_pos": bpos,  # 碗位置
            "bowl_rim_z": rim_z,  # 碗缘高度
            "bowl_floor_z": floor_z,  # 碗底高度
            "bowl_inner_radius": inner_r,  # 碗内半径
            "bowl_inner_lo": bpos[..., :2] - r_ok,  # 碗内区域下界
            "bowl_inner_hi": bpos[..., :2] + r_ok,  # 碗内区域上界
            "duck_in_bowl": in_bowl.to(torch.float32).reshape(one.shape),  # 鸭是否在碗内（浮点）
            "duck_hand_contact": touch,  # 鸭与手接触标志
            "duck_rest_ticks": self._rest_ticks.to(torch.float32).reshape(one.shape),  # 静止计数
        }

    def _is_success(self, obs) -> torch.Tensor:  # 成功判定钩子
        return obs["state"]["other"]["duck_rest_ticks"][..., 0] >= REST_FRAMES  # 静止计数达标即成功

    def _is_failure(self, obs) -> torch.Tensor:  # 失败判定钩子
        return obs["state"]["other"]["duck_pos"][..., 2] < TABLE_Z - 0.1  # 鸭掉下桌面即失败
