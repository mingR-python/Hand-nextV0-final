"""Bimanual fold-glasses rigid environment.

Two arms share a workspace and must fold a pair of articulated glasses resting
on a tray.
"""
# 模块文档字符串：双臂折叠眼镜刚体环境；双臂共享工作空间，折叠放在托盘上的一副可动眼镜

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

from typing import Any  # 任意类型占位符

import genesis as gs  # Genesis 物理仿真引擎
import torch  # PyTorch 张量计算库

from dexsuite.core.registry import register_env  # 环境注册装饰器
from dexsuite.environments.base_env import BaseEnv  # 基础环境类
from dexsuite.utils import get_object_path  # 获取资源文件路径

# Simulation  # 仿真参数
SIM_DT = 0.01  # 仿真时间步长（秒）
SUBSTEPS = 2  # 每步子步数
HORIZON = 40_000  # 回合最大步数

# Tray  # 托盘参数
TRAY_BASE = (0.35, 0.21, 0.00)  # 托盘基准位置
TRAY_EULER = (0.0, 0.0, 180.0)  # 托盘欧拉角（度）
TRAY_SCALE = 0.0017  # 托盘缩放（OBJ 单位毫米转米）

# Task  # 任务参数
GLASSES_SCALE = 0.10  # 眼镜缩放

# Success / failure thresholds  # 成功/失败阈值
REST_FRAMES = 2  # 静置判定帧数
REST_LIN_V_MAX = 0.15  # 静置线速度阈值（米/秒）
REST_ANG_V_MAX = 2.00  # 静置角速度阈值（弧度/秒）
TCP_CLEARANCE = 0.06  # TCP 远离判据距离（米）
HINGE_THR_HI = abs(1.39)  # 铰链角度上限（约 80 度）
HINGE_THR_LO = abs(1.047)  # 铰链角度下限（约 60 度）
REQUIRE_TCP_CLEAR = False  # 若为 True，成功判定需额外要求双手离开


@register_env("bimanual_fold_glasses")  # 注册环境名为 bimanual_fold_glasses
class BimanualFoldGlassesEnv(BaseEnv):  # 双臂折叠眼镜环境类
    """Two arms fold a pair of glasses that rests on a tray."""
    # 类文档字符串：双臂折叠放在托盘上的一副眼镜

    allowed_modes = ("bimanual",)  # 允许的模式：仅双臂

    def __init__(  # 构造函数
        self,
        *,
        robot,  # 机器人配置
        cameras,  # 相机配置
        sim,  # 仿真配置
        render_mode: str | None = None,  # 渲染模式
        seed: int | None = None,  # 随机种子
        **scene_kw,  # 其余场景关键字参数
    ):
        super().__init__(  # 调用父类初始化
            robot_options=robot,  # 传入机器人配置
            cameras_options=cameras,  # 传入相机配置
            sim_options=sim,  # 传入仿真配置
            render_mode=render_mode,  # 传入渲染模式
            seed=seed,  # 传入随机种子
            sim_dt=SIM_DT,  # 传入仿真时间步长
            substeps=SUBSTEPS,  # 传入子步数
            horizon=HORIZON,  # 传入回合长度
            **scene_kw,  # 透传额外场景参数
        )
        self._resting = 0  # 初始化静置计数

    # -------------------------- scene setup --------------------------  # 场景搭建分节
    def _setup_scene(self) -> None:  # 场景搭建钩子
        tray_obj = get_object_path("tools/tray/tray.obj")  # 获取托盘资源路径
        self.tray = self.scene.add_entity(  # 添加托盘实体
            morph=gs.morphs.Mesh(  # 使用网格形态
                file=str(tray_obj),  # 资源文件路径
                scale=TRAY_SCALE,  # 缩放
                pos=TRAY_BASE,  # 位置
                euler=TRAY_EULER,  # 欧拉角
                fixed=True,  # 固定
                decimate_face_num=100,  # 网格面数简化到 100
                convexify=False,  # 不做凸化
            ),
            material=gs.materials.Rigid(),  # 刚体材质
            surface=gs.surfaces.Plastic(color=(0.85, 0.0, 0.85), roughness=0.6),  # 品红色塑料表面
        )

        glass_urdf = get_object_path("partnet/glasses/mobility.urdf")  # 获取眼镜 URDF 资源路径
        self.glasses = self.scene.add_entity(  # 添加眼镜实体
            morph=gs.morphs.URDF(file=str(glass_urdf), scale=GLASSES_SCALE),  # 使用 URDF 形态并缩放
            material=gs.materials.Rigid(),  # 刚体材质
        )

    # ----------------------- episode lifecycle -----------------------  # 回合生命周期分节
    def _on_episode_start(self, envs_idx: torch.Tensor | None) -> None:  # 回合开始钩子
        self._resting = 0  # 清零静置计数
        self._fold_latched = [False, False]  # 初始化折叠锁定标志（左右铰链）

        num_reset_envs = (  # 计算本次复位的环境数量
            self.n_envs if envs_idx is None else int(torch.as_tensor(envs_idx).numel())  # 未指定则全部，否则按索引数
        )

        tray_pos = torch.tensor(TRAY_BASE, dtype=torch.float32, device=self.device)  # 托盘位置张量
        tray_quat = torch.tensor((0.7071068, 0.0, 0.0, -0.7071068), device=self.device)  # 托盘四元数张量
        if num_reset_envs > 1 or envs_idx is not None:  # 若需处理多个环境
            tray_pos = tray_pos.unsqueeze(0).expand(num_reset_envs, -1).contiguous()  # 广播托盘位置到多环境
            tray_quat = tray_quat.unsqueeze(0).expand(num_reset_envs, -1).contiguous()  # 广播托盘四元数到多环境

        self.tray.set_pos(tray_pos, envs_idx=envs_idx)  # 设置托盘位置
        self.tray.set_quat(tray_quat, envs_idx=envs_idx)  # 设置托盘四元数

        # place glasses above tray; let gravity settle them  # 将眼镜置于托盘上方，靠重力沉降到位
        tray_aabb = self.tray.get_AABB()  # 获取托盘 AABB 包围盒
        tray_aabb_min, tray_aabb_max = (  # 解包包围盒下界与上界
            (tray_aabb[0], tray_aabb[1])  # 单环境：直接取第 0、1 行
            if tray_aabb.ndim == 2  # 若为二维
            else (tray_aabb[:, 0, :], tray_aabb[:, 1, :])  # 多环境：沿第 1 维取 min/max
        )
        top_z = tray_aabb_max[..., 2]  # 托盘顶面 Z 坐标
        tray_center_x = (tray_aabb_min[..., 0] + tray_aabb_max[..., 0]) * 0.5  # 托盘中心 X
        tray_center_y = (tray_aabb_min[..., 1] + tray_aabb_max[..., 1]) * 0.5  # 托盘中心 Y

        glasses_pos = torch.stack(  # 眼镜位置：堆叠 x、y、z
            (tray_center_x, tray_center_y, top_z + 0.06),  # 中心 XY，顶面上方 0.06 米
            dim=-1,  # 最后一维拼接
        ).to(self.device)  # 转到设备
        glasses_quat = torch.tensor((1.0, 0.0, 0.0, 0.0), device=self.device)  # 眼镜单位四元数

        if glasses_pos.ndim == 1 and (num_reset_envs > 1 or envs_idx is not None):  # 若单环境样本但需多环境
            glasses_pos = (  # 广播眼镜位置到多环境
                glasses_pos.unsqueeze(0).expand(num_reset_envs, -1).contiguous()  # 加维并扩展
            )
        if glasses_quat.ndim == 1 and (num_reset_envs > 1 or envs_idx is not None):  # 若四元数一维但需多环境
            glasses_quat = (  # 广播眼镜四元数到多环境
                glasses_quat.unsqueeze(0).expand(num_reset_envs, -1).contiguous()  # 加维并扩展
            )

        self.glasses.set_pos(glasses_pos, envs_idx=envs_idx)  # 设置眼镜位置
        self.glasses.set_quat(glasses_quat, envs_idx=envs_idx)  # 设置眼镜四元数

        glasses_joint_positions = self.glasses.get_dofs_position()  # 获取眼镜自由度位置
        if int(glasses_joint_positions.shape[0]) < 2:  # 若自由度数少于 2
            raise RuntimeError("Glasses model must expose two revolute DOFs.")  # 报错：模型必须含两个转动自由度

    # --------------------------- helpers -----------------------------  # 辅助函数分节
    def _hinge_angles(self):  # 读取两个铰链自由度角度
        """Read the two hinge DOFs directly from the entity."""
        # 方法文档字符串：直接从实体读取两个铰链自由度
        joints_by_name = {j.name: j for j in self.glasses.joints}  # 按名字建立关节索引
        hinge_joint_0 = joints_by_name["joint_0"]  # 取铰链关节 0
        hinge_joint_1 = joints_by_name["joint_1"]  # 取铰链关节 1

        def _idx_local(j):  # 内部函数：取关节局部自由度索引
            il = getattr(j, "dof_idx_local", None)  # 读取局部自由度索引属性
            return int(il[0] if isinstance(il, (list, tuple)) else il)  # 若为序列取首个，否则直接转 int

        hinge0_dof_index = _idx_local(hinge_joint_0)  # 铰链 0 自由度索引
        hinge1_dof_index = _idx_local(hinge_joint_1)  # 铰链 1 自由度索引

        glasses_joint_positions = self.glasses.get_dofs_position()  # 获取当前自由度位置
        return (  # 返回两个铰链角度
            float(glasses_joint_positions[hinge0_dof_index].item()),  # 铰链 0 角度
            float(glasses_joint_positions[hinge1_dof_index].item()),  # 铰链 1 角度
        )

    # ---------------------------- I/O --------------------------------  # 观测输入输出分节
    def _get_extra_obs(self) -> dict[str, Any]:  # 额外观测钩子
        try:  # 尝试获取托盘顶面 Z
            aabb = self.tray.get_AABB()  # 获取托盘包围盒
            top_z = float(aabb[1, 2].item())  # 取上界 Z 作为顶面
        except Exception:  # 若失败
            top_z = 0.0  # 兜底为 0.0
        try:  # 尝试读取铰链角度
            q0, q1 = self._hinge_angles()  # 读取两个铰链角度
        except Exception:  # 若失败
            q0 = q1 = 0.0  # 兜底为 0.0

        return {  # 返回额外观测字典
            "tray_top_z": torch.tensor(  # 托盘顶面 Z
                [top_z],  # 值
                dtype=torch.float32,  # 浮点 32 位
                device=self.device,  # 放在设备上
            ),
            "hinge_angles": torch.tensor(  # 铰链角度
                [q0, q1],  # 两个角度
                dtype=torch.float32,  # 浮点 32 位
                device=self.device,  # 放在设备上
            ),
            "glasses_pos": self.glasses.get_pos()  # 眼镜位置（若存在）
            if hasattr(self, "glasses")  # 条件判断：存在 glasses 属性
            else torch.zeros(3, device=self.device),  # 否则零向量
        }
