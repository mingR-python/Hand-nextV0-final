# 模块说明：将 Genesis 相机与 DexSuite 的观测体系集成。
# 相机位置使用世界坐标（米），四元数采用 WXYZ 顺序，渲染张量按环境数批处理。
# 动态相机会在场景构建后挂载到夹爪连杆上，并可输出 RGB、深度、分割和法向等模态。
"""Integrate Genesis cameras with DexSuite observations.

Camera positions use world-frame meters, quaternions use WXYZ order, and rendered tensors are batched over environments. Dynamic cameras attach to gripper links after scene build and can expose RGB, depth, segmentation, and normal modalities.
"""

from __future__ import annotations  # 启用延迟注解求值（PEP 563）

import genesis as gs  # 导入 Genesis 仿真引擎并简写为 gs
import torch  # 导入 PyTorch 张量库，用于渲染结果张量
from gymnasium import spaces  # 导入 Gymnasium 的观测空间定义

from dexsuite.options import CamerasOptions, DynamicCamOptions, StaticCamOptions  # 导入相机配置选项类
from dexsuite.utils import get_n_envs  # 导入获取环境数量（批大小）的工具函数
from dexsuite.utils.camera_utils import (  # 从相机工具模块导入若干辅助函数
    dynamic_camera_overrides,  # 解析动态相机的覆盖配置
    dynamic_camera_targets,  # 计算动态相机的挂载目标（双臂展开等）
    normalize_quat_wxyz,  # 归一化并规整 WXYZ 顺序的四元数
    select_dynamic_camera_override,  # 依据机械臂/夹爪选择具体的动态相机覆盖配置
)
from dexsuite.utils.options_utils import load_config  # 导入加载 YAML 配置文件的工具函数
from dexsuite.utils.space_utils import float_box, frame_to_tensor, int32_box, uint8_box  # 导入观测空间构造与帧转换工具


class CameraSystem:  # 相机系统类：管理 Genesis 场景中的静态与动态相机
    # 说明：相机的创建在场景存在后进行；动态挂载在机器人实体构建后附加。
    # 观测空间与所配置的模态和图像分辨率保持一致。
    # 属性 cam_options 为相机配置对象；scene 为拥有相机实体的 Genesis 场景；
    # robot 为用于动态相机挂载的机器人封装；device 为渲染张量所在的 torch 设备。
    """Manage static and dynamic cameras within a Genesis scene.

    Camera creation happens once the scene exists, while dynamic mounts are attached after robot entities are built. Observation spaces mirror the configured modalities and image resolutions.

    Attributes:
        cam_options: Camera configuration object.
        scene: Genesis scene that owns camera entities.
        robot: Robot wrapper used for dynamic camera attachment.
        device: Torch device used for rendered tensors.
    """

    def __init__(  # 构造方法
        self,  # 实例自身
        scene: gs.Scene,  # 拥有相机实体的 Genesis 场景
        robot,  # 用于动态相机挂载的机器人封装
        cam_options: CamerasOptions,  # 相机配置对象
        gui: bool | dict[str, bool] | None = None,  # 相机 GUI 可视化的全局覆盖开关（可选）
    ) -> None:  # 返回类型为空
        # 说明：初始化相机系统对象。
        """Initialize the object.

        Args:
        scene: Genesis scene that owns camera entities.
        robot: Robot wrapper used for dynamic camera attachment.
        cam_options: Camera configuration object.
        gui: Global override for camera GUI visualization. Defaults to None.
        """
        self.scene: gs.Scene = scene  # 保存 Genesis 场景引用
        self.robot = robot  # 保存机器人封装引用
        if isinstance(gui, dict):  # 若 GUI 覆盖为字典形式
            if any(not isinstance(name, str) for name in gui):  # 检查字典键是否全为字符串
                raise TypeError("CameraSystem.gui mapping keys must be strings.")  # 键非字符串则报类型错误
            if any(not isinstance(enabled, bool) for enabled in gui.values()):  # 检查字典值是否全为布尔
                raise TypeError("CameraSystem.gui mapping values must be bools.")  # 值非布尔则报类型错误
        elif gui is not None and not isinstance(gui, bool):  # 否则若既不是 None 也不是布尔
            raise TypeError("CameraSystem.gui must be a bool, dict, or None.")  # 报类型错误
        self.gui = gui  # 保存 GUI 覆盖配置
        self.cam_options = cam_options  # 保存相机配置对象

        # camera name -> (gs.Camera, modality_flags)
        # 相机名到 (相机对象, 模态标志字典) 的映射，初始为空。
        self._cams: dict[str, tuple[gs.Camera, dict[str, bool]]] = {}  # 已创建相机的登记表
        # camera name -> (gs.Camera, DynamicCamOptions, hand_ent, root_link)
        # 动态相机名到 (相机对象, 动态相机配置, 手部实体, 根连杆名) 的映射，初始为空。
        self._dyn_specs: dict[  # 动态相机挂载规格登记表
            str,  # 键为相机名
            tuple[gs.Camera, DynamicCamOptions, gs.Entity, str],  # 值为四元组：相机、配置、实体、根连杆名
        ] = {}  # 初始为空字典

    @property  # 属性装饰器
    def num_cameras(self) -> int:  # 已注册相机数量属性
        """Return the number of registered cameras."""  # 说明：返回已注册相机数量
        return len(self._cams)  # 返回登记表中相机的个数

    def get_camera(self, name: str) -> gs.Camera:  # 按名称返回相机对象
        """按观测名称返回相机，便于读取标定参数。"""  # 中文 docstring：按观测名称返回相机
        return self._cams[name][0]  # 返回该名称对应的相机对象（元组首元素）

    # ---------------- helpers: enumerate grippers ----------------
    # 辅助函数：枚举机器人上的所有夹爪。
    def _all_grippers(self) -> list[tuple[str, gs.Entity, str, object, object]]:  # 枚举机器人上的所有夹爪
        # 说明：先检测双臂配置（robot.left、robot.right），再回退到单臂配置（robot.hand_ent）。
        # ModularRobot 的 hand_ent 是独立夹爪实体，gripper_obj 是 GripperModel；
        # IntegratedRobot 的 hand_ent 等于 arm_ent，gripper_obj 是 _HandProxy；
        # 双臂情况则自动检测 'left'/'right' 子机器人。
        # 返回：元组列表，每个元组含 (label, hand_ent, root_link_name, manip_obj, gripper_obj)。
        #   label（str）：'left'、'right' 或 'arm'；hand_ent（gs.Entity）：包含夹爪的实体；
        #   root_link_name（str）：夹爪根连杆名；manip_obj（object）：机械臂对象；gripper_obj（object）：夹爪对象。
        # 抛出：RuntimeError 当机器人上找不到任何夹爪时。
        """Enumerates all grippers present on the robot.

        Detects bimanual setups (robot.left, robot.right) first,
        then falls back to a single-arm setup (robot.hand_ent).

        - ModularRobot: hand_ent is the separate gripper entity; gripper_obj is
          a GripperModel.
        - IntegratedRobot: hand_ent == arm_ent; gripper_obj is the _HandProxy.
        - Bimanual: we detect 'left'/'right' sub-robots automatically.

        Returns:
            A list of tuples, where each tuple contains:
            (label, hand_ent, root_link_name, manip_obj, gripper_obj).
            - label (str): 'left', 'right', or 'arm'.
            - hand_ent (gs.Entity): The entity containing the gripper.
            - root_link_name (str): Name of the gripper's root link.
            - manip_obj (object): The manipulator object (e.g., arm).
            - gripper_obj (object): The gripper object.

        Raises:
            RuntimeError: If no grippers could be found on the robot.
        """
        grippers: list[tuple[str, gs.Entity, str, object, object]] = []  # 初始化夹爪枚举结果列表

        # Bimanual robot wrapper if present.
        # 若存在双臂机器人封装（同时有 left 和 right 属性）。
        if hasattr(self.robot, "left") and hasattr(self.robot, "right"):  # 判断是否为双臂机器人
            for side in ("left", "right"):  # 依次遍历左、右两侧
                side_obj = getattr(self.robot, side)  # 取该侧的子机器人对象
                if (  # 检查该侧是否具备夹爪所需属性
                    hasattr(side_obj, "hand_ent")  # 是否有手部实体
                    and hasattr(side_obj, "gripper")  # 是否有夹爪对象
                    and hasattr(side_obj.gripper, "root_link")  # 夹爪是否有根连杆名
                ):
                    grippers.append(  # 将该侧夹爪信息加入结果列表
                        (
                            side,  # 标签：'left' 或 'right'
                            side_obj.hand_ent,  # 手部实体
                            side_obj.gripper.root_link,  # 夹爪根连杆名
                            side_obj.manip,  # 机械臂对象
                            side_obj.gripper,  # 夹爪对象
                        ),
                    )

        # Single-arm (modular or integrated) at top-level
        # 顶层单臂（模块化或一体化）情况。
        elif (  # 否则若顶层对象具备夹爪所需属性
            hasattr(self.robot, "hand_ent")  # 是否有手部实体
            and hasattr(self.robot, "gripper")  # 是否有夹爪对象
            and hasattr(self.robot.gripper, "root_link")  # 夹爪是否有根连杆名
        ):
            grippers.append(  # 将顶层单臂夹爪信息加入结果列表
                (
                    "arm",  # 标签：'arm'
                    self.robot.hand_ent,  # 手部实体
                    self.robot.gripper.root_link,  # 夹爪根连杆名
                    getattr(self.robot, "manip", None),  # 机械臂对象（可能不存在则为 None）
                    self.robot.gripper,  # 夹爪对象
                ),
            )

        if not grippers:  # 若最终未找到任何夹爪
            raise RuntimeError(  # 抛出运行时错误
                "CameraSystem: could not find any gripper(s) on the robot.",  # 错误信息
            )
        return grippers  # 返回夹爪枚举结果列表

    def _resolve_dynamic_spec(  # 将动态相机条目解析为具体配置
        self,  # 实例自身
        entry: DynamicCamOptions | str,  # 动态相机配置对象或预设名
        manip_obj,  # 机械臂对象（用于一体化匹配）
        gripper_obj,  # 夹爪对象（用于模块化匹配）
    ) -> DynamicCamOptions:  # 返回解析后的动态相机配置
        # 说明：若 entry 已是 DynamicCamOptions 则直接返回；
        # 若为字符串则视为预设名并在 cameras.yaml 默认配置中查找。
        # 预设选择逻辑：1. 模块化夹爪（有 _registry_name）优先用 overrides[gripper_id]；
        # 2. 一体化（无 _registry_name）用 overrides[manip_id]；3. 回退用 preset["default"]。
        # 选中块可自带 fov 与 res，否则使用预设级的值。
        # 抛出：TypeError 当 entry 既非配置对象也非字符串；ValueError 当预设名找不到或缺 default 块。
        """Resolves a dynamic camera entry into a concrete DynamicCamOptions.

        If entry is already a DynamicCamOptions, it is returned directly. If
        entry is a string, it is treated as a preset name and looked up in the
        cameras.yaml defaults.

        The selection logic for presets is:
        1. If modular gripper (has _registry_name): Try overrides[gripper_id].
        2. If integrated (no _registry_name): Try overrides[manip_id].
        3. Fallback: Use preset["default"].

        The selected block may carry its own `fov` and `res`; otherwise the
        preset-level values apply.

        Args:
            entry: A DynamicCamOptions instance or a string preset name.
            manip_obj: The manipulator object (for integrated matching).
            gripper_obj: The gripper object (for modular matching).

        Returns:
            A concrete DynamicCamOptions instance with resolved settings.

        Raises:
            TypeError: If entry is not a DynamicCamOptions or a string.
            ValueError: If the preset string is not found or if a
                matching override or 'default' block is missing in the preset.
        """
        if isinstance(entry, DynamicCamOptions):  # 若 entry 已是具体配置对象
            return entry  # 已为具体配置对象，直接返回

        if not isinstance(entry, str):  # 若 entry 也不是字符串
            raise TypeError(  # 报类型错误
                "Dynamic camera entry must be a DynamicCamOptions or a preset string.",  # 错误信息
            )

        preset = self._get_dynamic_preset(entry)  # 根据预设名加载动态相机预设字典
        default = preset.get("default") or {}  # 取预设的 default 块（缺失则为空字典）
        if not isinstance(default, dict):  # 若 default 块不是映射
            raise TypeError(f"Dynamic preset '{entry}' default must be a mapping.")  # 报类型错误

        overrides = dynamic_camera_overrides(preset, entry)  # 解析该预设下的覆盖配置
        choice = select_dynamic_camera_override(  # 依据机械臂/夹爪选择应使用的覆盖块
            entry=entry,  # 预设名
            default=default,  # 默认块
            overrides=overrides,  # 覆盖配置
            manip_obj=manip_obj,  # 机械臂对象
            gripper_obj=gripper_obj,  # 夹爪对象
        )
        merged = {**default, **choice}  # 合并默认块与选中块（选中块优先）
        pos = tuple(merged.get("pos_offset", (0.0, 0.0, 0.0)))  # 读取位置偏移并转为元组
        quat = tuple(merged.get("quat_offset", (1.0, 0.0, 0.0, 0.0)))  # 读取四元数偏移并转为元组
        fov = float(merged.get("fov", preset.get("fov", 60.0)))  # 读取视场角（缺省回退预设值 60）
        res = tuple(merged.get("res", preset.get("res", (224, 224))))  # 读取分辨率并转为元组
        gui = choice.get("gui", default.get("gui", preset.get("gui", False)))  # 逐级读取 GUI 开关

        return DynamicCamOptions(  # 构造并返回解析后的动态相机配置
            link=merged.get("link"),  # 挂载连杆名
            pos_offset=pos,  # 位置偏移
            quat_offset=quat,  # 四元数偏移
            fov=fov,  # 视场角
            res=res,  # 分辨率
            gui=gui,  # GUI 开关
            near=float(merged.get("near", preset.get("near", 0.1))),  # 近裁剪距离
            far=float(merged.get("far", preset.get("far", 20.0))),  # 远裁剪距离
        )

    @staticmethod  # 静态方法装饰器
    def _get_dynamic_preset(entry: str) -> dict:  # 按预设名加载动态相机预设字典
        camera_defaults = load_config("cameras")  # 加载 cameras 配置文件
        dynamic_defaults = camera_defaults.get("dynamic", {})  # 取 dynamic 节（缺省为空字典）
        preset = dynamic_defaults.get(entry)  # 取指定预设名对应的条目
        if not isinstance(preset, dict):  # 若该预设不是映射
            raise TypeError(  # 报类型错误
                f"Dynamic preset '{entry}' must resolve to a mapping in cameras.yaml.",  # 错误信息
            )
        return preset  # 返回预设字典

    @staticmethod  # 静态方法装饰器
    def _dynamic_overrides(preset: dict, entry: str) -> dict[str, object]:  # 解析动态相机覆盖配置
        return dynamic_camera_overrides(preset, entry)  # 直接转发给工具函数

    # ---------------- lifecycle ----------------
    # 生命周期相关方法。
    def _camera_gui(  # 计算单个相机规格的 Genesis GUI 开关
        self,  # 实例自身
        name: str,  # 相机名
        spec: StaticCamOptions | DynamicCamOptions,  # 相机规格（静态或动态）
    ) -> bool:  # 返回布尔 GUI 开关
        """Return the Genesis GUI flag for an individual camera spec."""  # 说明：返回单个相机规格的 GUI 开关
        if isinstance(self.gui, bool):  # 若全局覆盖为布尔
            return self.gui  # 直接返回该布尔值
        if isinstance(self.gui, dict):  # 若全局覆盖为字典
            return self.gui.get(name, spec.gui)  # 按相机名取，缺省用规格自身值
        return spec.gui  # 否则使用规格自身配置

    def create(self) -> None:  # 创建所有静态与动态相机
        # 说明：静态相机严格按 cam_options.static 定义创建。
        # 动态相机挂载到发现的夹爪上：单臂时每个动态条目创建一台相机；
        # 双臂时通用名（如 "wrist"）展开为 "left_wrist" 与 "right_wrist"，
        # 带 left_/right_ 前缀（或 _left/_right 后缀）的侧别名只为对应侧创建。
        """Create all static and dynamic cameras.

        Static cameras are created exactly as defined in cam_options.static.

        Dynamic cameras are attached to discovered grippers:
        - Single-arm: each dynamic entry creates exactly one camera.
        - Bimanual:
          - Generic names (for example, "wrist") expand to "left_wrist" and
            "right_wrist".
          - Side-specific names using a left_ or right_ prefix (or _left/_right
            suffix) are created only for the matching side.
        """
        enabled = set(self.cam_options.modalities)  # 将启用的模态列表转为集合以便查询
        flags = {  # 构造各可选模态的启用标志字典
            "depth": "depth" in enabled,  # 是否启用深度
            "segmentation": "segmentation" in enabled,  # 是否启用分割
            "normal": "normal" in enabled,  # 是否启用法向
        }

        # Static
        # 静态相机创建循环。
        for name, spec in self.cam_options.static.items():  # 遍历每个静态相机配置
            if not isinstance(spec, StaticCamOptions):  # 若条目类型不正确
                raise TypeError("Static entries must be StaticCamOptions.")  # 报类型错误
            cam = self.scene.add_camera(  # 在场景中添加静态相机
                pos=tuple(spec.pos),  # 世界系位置（转元组）
                lookat=tuple(spec.lookat),  # 视线目标点（转元组）
                up=tuple(spec.up),  # 相机向上方向（转元组）
                fov=float(spec.fov),  # 视场角（转浮点）
                res=tuple(spec.res),  # 分辨率（转元组）
                GUI=self._camera_gui(name, spec),  # GUI 开关
                near=float(spec.near),  # 近裁剪距离
                far=float(spec.far),  # 远裁剪距离
            )
            self._cams[name] = (cam, flags)  # 将相机与模态标志登记到相机表

        # Dynamic
        # 动态相机创建部分。
        grippers = self._all_grippers()  # 枚举机器人上的所有夹爪
        by_label: dict[str, tuple[gs.Entity, str, object, object]] = {  # 构建按标签索引的夹爪信息表
            label: (hand_ent, root_link, manip_obj, gripper_obj)  # 值为四元组：实体、根连杆、机械臂对象、夹爪对象
            for (label, hand_ent, root_link, manip_obj, gripper_obj) in grippers  # 解包每个夹爪元组
        }
        is_bimanual = "left" in by_label and "right" in by_label  # 判断是否双臂（同时存在 left 与 right）

        for requested_name, entry in self.cam_options.dynamic.items():  # 遍历每个动态相机配置
            targets = dynamic_camera_targets(  # 计算该动态相机应创建的挂载目标
                requested_name,  # 请求的相机名
                is_bimanual=is_bimanual,  # 是否双臂
                single_label=grippers[0][0],  # 单臂时的标签
            )

            for name, label in targets:  # 遍历展开后的每个目标（名称、标签）
                if name in self._cams:  # 若相机名已存在
                    raise ValueError(f"Duplicate camera name '{name}'.")  # 报重复名称错误
                if label not in by_label:  # 若标签未在夹爪表中
                    raise ValueError(  # 报未知夹爪标签错误
                        f"Dynamic camera '{name}' targets unknown gripper "  # 错误信息前半
                        f"label '{label}'.",  # 错误信息后半
                    )

                hand_ent, root_link, manip_obj, gripper_obj = by_label[label]  # 解包该标签对应的夹爪信息
                spec = self._resolve_dynamic_spec(entry, manip_obj, gripper_obj)  # 解析出具体动态相机配置

                cam = self.scene.add_camera(  # 在场景中添加动态相机（初始占位位姿）
                    pos=(0.0, 0.0, 0.0),  # 占位位置（挂载时会更新）
                    lookat=(0.0, 0.0, 0.0),  # 占位视线目标
                    fov=float(spec.fov),  # 视场角
                    res=tuple(spec.res),  # 分辨率
                    GUI=self._camera_gui(name, spec),  # GUI 开关
                    near=float(spec.near),  # 近裁剪距离
                    far=float(spec.far),  # 远裁剪距离
                )
                self._cams[name] = (cam, flags)  # 将相机与模态标志登记到相机表
                self._dyn_specs[name] = (cam, spec, hand_ent, root_link)  # 登记动态相机挂载规格

    def mount(self) -> None:  # 将动态相机挂载到夹爪根连杆（按环境）
        """Attach dynamic cams to the gripper root_link (per env)."""  # 说明：把动态相机挂载到夹爪根连杆
        batch_size = get_n_envs()  # 获取环境数量（批大小）

        for cam, spec, hand_ent, root_link in self._dyn_specs.values():  # 遍历每个动态相机规格
            link_obj = hand_ent.get_link(root_link)  # 取得夹爪根连杆对象

            px, py, pz = map(float, spec.pos_offset)  # 解包位置偏移并转为浮点
            w, x, y, z = normalize_quat_wxyz(spec.quat_offset)  # 归一化四元数并规整为 WXYZ 顺序

            # link->camera transform
            # 由四元数构造连杆到相机的齐次变换矩阵。
            xx, yy, zz = x * x, y * y, z * z  # 预计算四元数各分量平方
            xy, xz, yz = x * y, x * z, y * z  # 预计算四元数各分量叉乘
            wx, wy, wz = w * x, w * y, w * z  # 预计算 w 与各分量的乘积
            transform = [  # 组装 4x4 齐次变换矩阵
                [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), px],  # 第一行：旋转 + x 平移
                [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), py],  # 第二行：旋转 + y 平移
                [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), pz],  # 第三行：旋转 + z 平移
                [0.0, 0.0, 0.0, 1.0],  # 齐次底行
            ]

            if batch_size > 1:  # 若存在多个并行环境
                for _env_id in range(batch_size):  # 逐环境进行挂载
                    cam.attach(link_obj, transform)  # 将该相机挂载到该环境的连杆
            else:  # 单环境情况
                cam.attach(link_obj, transform)  # 直接挂载到连杆

    @staticmethod  # 静态方法装饰器
    def _shape_hw(  # 计算某分辨率下的观测形状
        res_hw: tuple[int, int],  # 分辨率（宽、高）
        channels: int | None,  # 通道数（无通道时为 None）
        *,  # 后续参数须以关键字传递
        batch_size: int,  # 环境批大小
    ) -> tuple[int, ...]:  # 返回形状元组
        """Return the observation shape for a camera resolution."""  # 说明：返回相机分辨率的观测形状
        width, height = int(res_hw[0]), int(res_hw[1])  # 解包宽高并转为整数
        if batch_size > 1:  # 若为批处理（多环境）
            return (  # 返回批处理形状
                (batch_size, height, width, channels)  # 有通道时形状为 (B, H, W, C)
                if channels  # 判断是否有通道
                else (batch_size, height, width)  # 无通道时形状为 (B, H, W)
            )
        return (height, width, channels) if channels else (height, width)  # 单环境形状（含或不含通道）

    @classmethod  # 类方法装饰器
    def _camera_space(  # 构造单个相机的观测空间字典
        cls,  # 类本身
        res_hw: tuple[int, int],  # 分辨率（宽、高）
        *,  # 后续参数须以关键字传递
        batch_size: int,  # 环境批大小
        want_depth: bool,  # 是否需要深度
        want_seg: bool,  # 是否需要分割
        want_norm: bool,  # 是否需要法向
    ) -> spaces.Dict:  # 返回 Gymnasium 字典观测空间
        """Build the observation-space dictionary for one camera."""  # 说明：为单个相机构建观测空间字典
        items: dict[str, spaces.Box] = {  # 初始化各模态空间字典（RGB 必含）
            "rgb": uint8_box(  # RGB 为 uint8 空间
                0,  # 下界 0
                255,  # 上界 255
                shape=cls._shape_hw(res_hw, 3, batch_size=batch_size),  # 形状为 (H, W, 3) 或 (B, H, W, 3)
            ),
        }
        if want_depth:  # 若需要深度模态
            items["depth"] = float_box(  # 深度为浮点空间
                0.0,  # 下界 0
                float("inf"),  # 上界正无穷
                shape=cls._shape_hw(res_hw, None, batch_size=batch_size),  # 形状为 (H, W) 或 (B, H, W)
            )
        if want_seg:  # 若需要分割模态
            items["segmentation"] = int32_box(  # 分割为 int32 空间
                0,  # 下界 0
                2_147_483_647,  # 上界 INT32 最大值
                shape=cls._shape_hw(res_hw, None, batch_size=batch_size),  # 形状为 (H, W) 或 (B, H, W)
            )
        if want_norm:  # 若需要法向模态
            items["normal"] = float_box(  # 法向为浮点空间
                -1.0,  # 下界 -1
                1.0,  # 上界 1
                shape=cls._shape_hw(res_hw, 3, batch_size=batch_size),  # 形状为 (H, W, 3) 或 (B, H, W, 3)
            )
        return spaces.Dict(items)  # 返回由上述模态构成的字典空间

    def obs_space(self) -> dict[str, spaces.Dict]:  # 构建所有相机的 Gymnasium 观测空间
        # 说明：返回以相机名为键、spaces.Dict 为值的字典；
        # 每个相机字典将模态名（如 "rgb"、"depth"）映射到 spaces.Box。
        # 形状（B=环境数、H=高、W=宽）：单环境时 rgb/normal 为 (H,W,3)，depth/segmentation 为 (H,W)；
        # 批处理时 rgb/normal 为 (B,H,W,3)，depth/segmentation 为 (B,H,W)。
        # 数据类型：rgb 为 uint8[0..255]；depth 为 float32[0..+inf)；segmentation 为 int32[0..INT32_MAX]；normal 为 float32[-1..1]。
        """Builds the Gymnasium observation space for all cameras.

        The space is a dictionary mapping camera names to spaces.Dict objects.
        Each per-camera dictionary maps modality names (for example, "rgb" and
        "depth") to a spaces.Box.

        The shapes and data types are as follows:

        Shapes (B = number of environments, H = height, W = width):
            - single env (B=1):
                - rgb/normal: (H, W, 3)
                - depth/segmentation: (H, W)
            - batched (B>1):
                - rgb/normal: (B, H, W, 3)
                - depth/segmentation: (B, H, W)

        Dtypes:
            - rgb: uint8 [0..255]
            - depth: float32 [0..+inf)
            - segmentation: int32 [0..INT32_MAX]
            - normal: float32 [-1..1]

        Returns:
            dict[str, spaces.Dict]: Observation space for all cameras and modalities.
        """
        batch_size = get_n_envs()  # 获取环境数量
        enabled = set(self.cam_options.modalities)  # 将模态列表转为集合
        want_depth = "depth" in enabled  # 是否包含深度
        want_seg = "segmentation" in enabled  # 是否包含分割
        want_norm = "normal" in enabled  # 是否包含法向

        cams: dict[str, spaces.Dict] = {}  # 初始化相机观测空间结果字典

        for name, spec in getattr(self.cam_options, "static", {}).items():  # 遍历静态相机配置
            if not isinstance(spec, StaticCamOptions):  # 跳过类型不符的条目
                continue  # 继续下一项
            cams[name] = self._camera_space(  # 为该静态相机构建观测空间
                spec.res,  # 分辨率
                batch_size=batch_size,  # 批大小
                want_depth=want_depth,  # 是否深度
                want_seg=want_seg,  # 是否分割
                want_norm=want_norm,  # 是否法向
            )

        for name, (_cam, spec, _hand_ent, _root_link) in self._dyn_specs.items():  # 遍历动态相机规格
            cams[name] = self._camera_space(  # 为该动态相机构建观测空间
                spec.res,  # 分辨率
                batch_size=batch_size,  # 批大小
                want_depth=want_depth,  # 是否深度
                want_seg=want_seg,  # 是否分割
                want_norm=want_norm,  # 是否法向
            )

        return cams  # 返回所有相机的观测空间字典

    def render_all(self) -> dict[str, dict[str, torch.Tensor]]:  # 渲染所有相机请求的模态
        # 说明：输出形状直接来自 Genesis（不做额外处理）。
        # 返回：以相机名为键的字典，每个值为以模态名（如 'rgb'、'depth'）为键、渲染数据张量为值的字典。
        """Renders all requested modalities from all cameras.

        The output shapes come directly from Genesis (no extra massaging).

        Returns:
            A dictionary mapping camera names (str) to results.
            Each result is a dictionary mapping modality name
            (e.g., 'rgb', 'depth') to a torch.Tensor containing
            the rendered data.
        """
        enabled = tuple(self.cam_options.modalities)  # 将模态列表转为元组
        use_depth = "depth" in enabled  # 是否渲染深度
        use_seg = "segmentation" in enabled  # 是否渲染分割
        use_norm = "normal" in enabled  # 是否渲染法向

        rendered: dict[str, dict[str, torch.Tensor]] = {}  # 初始化渲染结果字典
        for name, (cam, _spec) in self._cams.items():  # 遍历每台已注册相机
            frames = cam.render(depth=use_depth, segmentation=use_seg, normal=use_norm)  # 调用相机渲染并取回帧列表
            rgb = frames[0]  # 第 0 帧为 RGB
            depth = frames[1] if len(frames) > 1 else None  # 若有第 1 帧则为深度，否则 None
            segmentation = frames[2] if len(frames) > 2 else None  # 若有第 2 帧则为分割，否则 None
            normal = frames[3] if len(frames) > 3 else None  # 若有第 3 帧则为法向，否则 None

            camera_frames: dict[str, torch.Tensor] = {}  # 初始化该相机的帧结果字典
            camera_frames["rgb"] = frame_to_tensor(rgb)  # 将 RGB 帧转为张量并写入
            if use_depth and depth is not None:  # 若启用深度且帧存在
                camera_frames["depth"] = frame_to_tensor(depth)  # 将深度帧转为张量并写入
            if use_seg and segmentation is not None:  # 若启用分割且帧存在
                camera_frames["segmentation"] = frame_to_tensor(segmentation)  # 将分割帧转为张量并写入
            if use_norm and normal is not None:  # 若启用法向且帧存在
                camera_frames["normal"] = frame_to_tensor(normal)  # 将法向帧转为张量并写入
            rendered[name] = camera_frames  # 将该相机的帧结果存入总结果
        return rendered  # 返回所有相机渲染结果
