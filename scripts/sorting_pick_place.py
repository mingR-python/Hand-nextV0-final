"""用视觉、BC-T 和分段控制在一轮仿真中完成物体分类（新场景 3 形状 × 3 深浅 = 9 件）。"""  # 中文释义：视觉 + BC-T 策略 + 分段关节控制完成分类抓取。

from __future__ import annotations  # 启用延迟注解求值

import json
import argparse  # 命令行参数解析
import math  # 数学函数
import subprocess  # 子进程（用于调用 ffmpeg）
from collections import Counter  # 计数器
from dataclasses import dataclass, replace  # 数据类装饰器与不可变记录改写
from pathlib import Path  # 路径操作

import cv2  # OpenCV 图像处理
import numpy as np  # 数值计算库
import torch  # PyTorch 张量计算
from PIL import Image, ImageDraw, ImageFont  # Pillow 图像、绘制与字体

from dexsuite.environments.single.sorting.grasp_expert import (  # 导入抓取专家常量与函数
    HOLD_STEPS, PHASES, grasp_contacts, joint_names, longest_stable_hold, match_reference,  # 抓取专家常量与函数列表
    named_hand_targets, rank_detections,  # 手型目标与检测排序
)  # 导入抓取专家常量与函数
from dexsuite.environments.single.sorting.layout import CLASSES, SHADE_LABELS, SHAPES, combo_label, combo_tag  # 导入类别、深浅标签、形状与组合标签
from dexsuite.environments.single.sorting.perception import remember_visible_objects  # 导入可见物体记忆函数
from dexsuite.environments.single.sorting.placement import SLOT_EXTENTS, placed_center_in_slot, placed_in_zone, placement_slots  # 导入放置判定、落点与颜色槽尺寸
from dexsuite.utils.orientation_utils import quat_mul_wxyz_torch, yaw_quat_wxyz_torch  # 导入四元数乘法与偏航四元数
from scripts.record_sorting_comparison import DEFAULT_FONT, FPS, HEIGHT, WIDTH, make_recording_env  # 导入录像常量与环境工厂
from scripts import train_sorting_act as act  # 导入 ACT 训练脚本
from scripts import train_sorting_bc_t as bct  # 导入 BC-T 训练脚本
from scripts.sorting_demo import _draw_detection  # 导入检测框绘制函数

CHECKPOINT = Path("outputs/sorting_grasps/bc-t-act-comparison-0.3.8/train/bc-t.pt")  # 默认 BC-T 检查点路径
CARRY_WRIST_Z = 0.30  # 搬运时手腕最低高度（米）
RELEASE_CLEARANCE_M = 0.002  # 释放时的额外离桌间隙（米）
MAX_ATTEMPTS_PER_OBJECT = 8  # 单个物体最大尝试次数
MAX_OPENING_LAYOUTS = 128  # 开局布局最大重采样次数
ZONE_LABELS = ("黄色区", "青色区", "品红区")  # 旧三类别任务的区域标签（仅 color_id 为空时使用，新场景见 SHAPES 区名）
YAW_OPTIONS = (0, -35, 35, -65, 65, -95, 95, 150, -150)  # 抓取偏航角候选（度）
# 实测（outputs/today02/probe_a / probe_b_resume / probe_c，300 组同 seed、同布局、同实体的配对）：
#   · 三个 0° 重复本身就有 28/300 组结果不一致 → 单次成功率差别含 ~9% 仿真噪声；
#   · 首次 0° 失败后重试 +35° 的留出集成功率 178/200，重试 -35° 为 172/200；
#   · 把 -35° 放在前面会显著变差（12 胜 43 负，p<1e-4）。
# 所以重试顺序用「0° → +35° → -35°」，不再按失败次数轮转。
RETRY_YAW_ORDER = (0, 35, -35)
SLOW_STAGES = {"抬升", "松手放置", "完全松手"}  # 需要慢放的关键阶段
# 用旧缓存坐标重试的次数上限（超过就必须先有一次独立可见观测）。
# 数据（pair08/09/10 + held02/03/04 的 58 次 retry_index>=1）：
#   重试一次的成功率 19/58 = 33%，是值得付的；但 BC-T 在 seed-216 里
#   连续 9 次缓存空抓把局面越拖越坏，所以必须有上限。
#   取 2 而不是 1：seed-221 实测「第 1 次盲重试 0° 失败、第 2 次 −35° 成功」，
#   上限设 1 会直接丢掉这一件。
MAX_BLIND_RETRIES = 2
# 物体连续这么多次独立重观测都不可见，才判定为丢失并停止用旧坐标重试。
LOST_AFTER_MISSES = 2
# 清障/恢复动作的到位容差：用末端位置误差（米）判定，不能用关节角误差。
# 关节误差会把「IK 收敛到另一个同一位姿的关节分支」误判成没恢复（实测出现过 0.52 rad，
# 而末端其实已在 home 位）。这里统一按 eef 位置误差 + 张开手型确认。
CLEARANCE_TOL_M = 0.02


@dataclass(frozen=True)  # 冻结数据类
class Command:  # 单条关节指令容器
    stage: str  # 阶段名
    wrist: torch.Tensor  # 手腕目标位姿
    fingers: torch.Tensor  # 手指目标关节值
    optional: bool = False  # 是否为可跳过的插值点（IK 不可达时不视为失败）


class SortingVideo:  # 将相机画面与阶段标签编码为 MP4
    """将独立相机的原生画面和阶段标签直接编码为 MP4。"""  # 格式化文本片段

    def __init__(self, camera, output, font_path, *, wrist_camera=None, wrist_pose_fn=None):  # 初始化录像器
        self.camera = camera  # 保存相机对象
        self.output = output  # 最终视频路径
        self.temp = output.with_suffix(".tmp.mp4")  # 临时视频路径
        self.font = ImageFont.truetype(str(font_path), 40)  # 加载 40 号中文字体
        self.small_font = ImageFont.truetype(str(font_path), 24)  # 标注用小号中文字体
        self.title = "桌面分类"  # 默认标题文字
        self.stage = None  # 当前阶段（用于慢放）
        self.wrist_camera = wrist_camera  # 机器人/腕部视角相机
        self.wrist_pose_fn = wrist_pose_fn  # 返回末端 TCP 的函数
        self.frames = 0  # 已写入帧计数

    def __enter__(self):  # 进入上下文时启动编码进程
        self.encoder = subprocess.Popen([  # 启动 ffmpeg 编码器
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",  # 输入参数
            "-pix_fmt", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),  # 像素格式、分辨率、帧率
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",  # 从标准输入读取并用 x264 编码
            "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.temp),  # 输出格式与临时文件
        ], stdin=subprocess.PIPE)  # 打开标准输入管道
        return self  # 返回自身

    def __exit__(self, exception_type, value, traceback):  # 退出上下文时结束编码
        self.encoder.stdin.close()  # 关闭标准输入
        code = self.encoder.wait()  # 等待编码进程结束
        if exception_type is None:  # 无异常时
            if code != 0:  # 编码失败
                raise RuntimeError("高清录像编码失败。")  # 抛出错误
            self.temp.replace(self.output)  # 临时文件替换为正式文件

    def set_stage(self, stage, class_id, slot, color_id=None):  # 更新视频标题
        self.stage = stage  # 记录当前阶段（用于关键步骤慢放）
        if color_id is None:  # 旧流程：只显示形状类别
            object_label = CLASSES[class_id].label  # 物体标签
            target_label = ZONE_LABELS[class_id]  # 区域标签
        else:  # 形状+深浅流程
            object_label = combo_label(class_id, color_id)  # 如“深立方体”
            target_label = f"{SHAPES[class_id].label}区·{SHADE_LABELS[color_id]}位"  # 形状区内的深浅槽位
        self.title = f"{stage}  |  {object_label} → {target_label}  |  落点 {slot + 1}"  # 拼接阶段与类别标题

    def frame(self, *, repeat=1):  # 抓取并写入一帧
        if getattr(self, "preview", False):
            if repeat == 1:
                self.tick += 1
                if self.tick % 6:
                    return
            else:
                repeat = 20 if repeat == 40 else (10 if repeat == 20 else 1)
            pixels = self.camera.render(rgb=True, depth=False)[0]
            if isinstance(pixels, torch.Tensor):
                pixels = pixels.cpu().numpy()
            image = Image.fromarray(pixels)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0,0,WIDTH,44), fill='#121d2d')
            draw.text((16,6), self.method + '    ' + self.title, font=self.small_font, fill='white')
            draw.rectangle((0,HEIGHT-42,WIDTH,HEIGHT), fill='#121d2d')
            label = self.yaw_label if repeat < 10 else ''
            draw.text((16,HEIGHT-38),f'{self.tick/20:05.1f} s    {label}',font=self.small_font,fill='#8fe3df')
            self.encoder.stdin.write(image.tobytes()*repeat)
            self.frames += repeat
            return
        if self.stage in SLOW_STAGES:  # 关键步骤慢放
            repeat = max(repeat, 2)  # 至少写两遍
        pixels = self.camera.render(rgb=True, depth=False)[0]  # 渲染 RGB 画面
        if isinstance(pixels, torch.Tensor):  # 若为张量
            pixels = pixels.cpu().numpy()  # 转为 NumPy 数组
        if pixels.shape != (HEIGHT, WIDTH, 3) or pixels.dtype != np.uint8:  # 校验尺寸与类型
            raise ValueError("录制相机未返回原生 1920×1080 彩色帧。")  # 抛出错误
        image = Image.fromarray(pixels)  # 转为 Pillow 图像
        draw = ImageDraw.Draw(image)  # 创建绘制对象
        border = draw.textbbox((43, 28), self.title, font=self.font, anchor="lt")  # 计算文字包围盒
        draw.rounded_rectangle((22, 13, border[2] + 20, border[3] + 18), radius=10, fill=(20, 24, 27))  # 绘制圆角背景
        draw.text((43, 28), self.title, font=self.font, fill="white", anchor="lt")  # 绘制标题文字
        draw.text((43, image.height - 46), "右上=机器人视角（腕部相机）",  # 图例
                  font=self.small_font, fill="white")  # 绘制图例
        if self.wrist_camera is not None and self.wrist_pose_fn is not None:  # 机器人视角画中画
            tcp = self.wrist_pose_fn()  # 末端 TCP 世界坐标
            if isinstance(tcp, torch.Tensor):  # 张量转 NumPy
                tcp = tcp.detach().cpu().numpy()
            tcp = np.asarray(tcp, dtype=float).reshape(3)  # 统一为 3 维
            camera_pos = tcp + np.array((0.0, 0.0, 0.18))  # 相机在 TCP 上方
            camera_look = tcp + np.array((0.0, 0.0, -0.03))  # 看向手和物体
            self.wrist_camera.set_pose(pos=camera_pos.tolist(), lookat=camera_look.tolist())  # 更新位姿
            wrist_pixels = self.wrist_camera.render(rgb=True, depth=False)[0]  # 渲染腕部画面
            if isinstance(wrist_pixels, torch.Tensor):  # 张量转 NumPy
                wrist_pixels = wrist_pixels.cpu().numpy()
            wrist_image = Image.fromarray(wrist_pixels).resize((480, 270))  # 缩放到画中画尺寸
            x0, y0 = image.width - 480 - 28, 64  # 右上角位置（给标签留空间）
            draw.rectangle((x0 - 4, y0 - 4, x0 + 484, y0 + 274), fill=(15, 18, 20))  # 边框
            draw.text((x0, y0 - 30), "机器人视角（腕部相机）", font=self.small_font, fill="white")  # 标签
            image.paste(wrist_image, (x0, y0))  # 粘贴腕部画面
        frame = image.tobytes()  # 转为原始字节
        for _ in range(repeat):  # 重复写入多次
            self.encoder.stdin.write(frame)  # 写入编码器
        self.frames += repeat  # 累计帧数


def segment(name, start, end, fingers, steps, *, final_fingers=None):  # 生成直线插值指令序列
    """沿直线按平滑进度插值，释放时同步打开手指。"""  # 格式化文本片段
    for index in range(1, steps + 1):  # 逐步生成
        blend = act.smooth(index / steps)  # 平滑归一化进度
        hand = fingers if final_fingers is None else fingers.lerp(final_fingers, blend)  # 手指插值
        yield Command(name, start.lerp(end, blend), hand)  # 产出单条指令


def save_opening_image(path, rgb, marks):  # 保存开局检测示意图
    """用检测框标识实例，在图旁列出对应世界坐标，避免标注互相遮挡。"""  # 格式化文本片段
    scale = 2  # 放大倍数
    image = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)  # 最近邻放大图像
    panel = np.full((image.shape[0], 452, 3), 28, dtype=np.uint8)  # 创建深色侧栏
    font = cv2.FONT_HERSHEY_SIMPLEX  # 字体
    cv2.putText(panel, "ID       X (m)      Y (m)      Z (m)", (20, 43), font, 0.74,  # 绘制侧栏表头文字
                (255, 255, 255), 1, cv2.LINE_AA)  # 绘制侧栏表头
    for index, (label, item) in enumerate(marks):  # 遍历每个标注
        _draw_detection(image, item, label, scale)  # 在主图画检测框
        x, y, z = item.position_m  # 读取世界坐标
        row = f"{label:<6}  {x:+.3f}     {y:+.3f}     {z:+.3f}"  # 格式化坐标行
        cv2.putText(panel, row, (20, 84 + index * 40), font, 0.65,  # 绘制坐标行文字
                    (245, 245, 245), 1, cv2.LINE_AA)  # 写入侧栏
    Image.fromarray(np.concatenate((image, panel), axis=1)).save(path)  # 拼接并保存图片


class Sorter:  # 单回合分类执行器
    """视觉负责选点，模型负责抓取，搬运和放置使用同一关节控制器。"""  # 格式化文本片段

    def __init__(self, env, predictions, seed, capture=None, *, layout_seed=None, yaw_selector=None, recovery=False,
                 recovery_identity=False, recovery_appearance=False, fixed_yaw=None):  # 初始化分类器
        self.env = env  # 保存环境
        self.predictions = predictions  # 保存各类别抓取预测
        self.camera = env.camera_sys.get_camera(act.CAMERA_NAME)  # 获取指定相机
        self.capture = capture  # 保存录像器（可选）
        self.recovery = recovery
        self.recovery_identity = bool(recovery_identity)
        self.recovery_appearance = bool(recovery_appearance)
        self.fixed_yaw = None if fixed_yaw is None else float(fixed_yaw)
        self.yaw_selector = yaw_selector  # 可选的 HandV2 PPO 高层偏航选择器
        self.decision_log = []
        self.recover_stats = []  # 每次恢复的真实到位结果
        self.reveal_stats = []  # 每次升臂清障的真实到位结果
        self.recovery_probe_log = []  # 恢复时色调候选及拒绝原因
        self.blind_used = {}  # 每个实体已用掉多少「无新观测的旧坐标重试」预算
        self.miss_counts = {}  # 每个实体「连续重观测仍不可见」的计数
        self.lost_entities = set()  # 判定为丢失、禁止再用旧坐标重试的实体
        self.instances_per_class = env.instances_per_class  # 每类实例数
        self.shape_color = getattr(env, "shape_color", False)  # 是否启用形状+颜色解耦
        self.slot_centers = {}  # 每个形状区的颜色落点（运行时填充）
        self.total_objects = len(env.objects)  # 物体总数
        self.steps = 0  # 环境步计数
        self.opening_samples = []  # 开局采样记录
        # 开局筛选发生在第一条关节指令之前，随后所有物体共用一个物理回合。
        rng = np.random.default_rng(seed)  # 初始化随机数生成器
        for index in range(MAX_OPENING_LAYOUTS if layout_seed is None else 1):  # 采样开局布局
            self.layout_seed = layout_seed if layout_seed is not None else (  # 确定布局种子
                seed if index == 0 else int(rng.integers(0, 2**32))  # 首轮用原种子否则随机生成
            )  # 确定本布局种子
            self.obs, _ = env.reset(seed=self.layout_seed)  # 以该种子重置环境
            self.opening_rgb, (objects, targets) = act._detect(  # 检测物体与目标
                self.obs, self.camera, shape_color=self.shape_color,  # 按需启用形状+颜色感知
                table_z=env.table_z,  # 传入桌面高度用于高度过滤
            )
            self.opening_objects = self.associated_objects(objects)  # 关联可见物体
            if self.shape_color:  # 形状+颜色模式：颜色槽位置直接由环境实体给出
                self.slot_centers = {  # 每个形状的两个颜色槽中心
                    shape_id: [  # 两个颜色槽
                        np.asarray(  # 转为 NumPy 数组
                            env.targets[shape_id * self.instances_per_class + color_id]  # 对应槽实体
                            .get_pos().cpu().numpy(),  # 世界坐标
                            dtype=float,
                        )
                        for color_id in range(self.instances_per_class)  # 遍历颜色
                    ]
                    for shape_id in range(len(CLASSES))  # 遍历形状
                }
                targets_ok = len(self.slot_centers) == len(CLASSES)  # 槽位完整
            else:  # 旧流程：从视觉检测得到三个区域
                self.opening_targets = {item.class_id: item for item in targets if item.position_m is not None}  # 按类别索引目标
                targets_ok = len(self.opening_targets) == len(CLASSES)  # 三个区域都可见
            self.opening_samples.append({  # 追加开局采样记录
                "seed": self.layout_seed, "objects": len(self.opening_objects),  # 布局种子与物体数
                "targets": (len(self.slot_centers) * self.instances_per_class  # 新模式的槽位数
                            if self.shape_color else len(self.opening_targets)),  # 旧模式的区域数
            })  # 记录本次采样
            if len(self.opening_objects) == self.total_objects and targets_ok:  # 全部识别成功
                break  # 退出采样
        self.entity_slot = {}  # 每个实体对应的槽位（0=最左/最深）
        self.slot_value = {}  # 每个槽位的亮度
        if self.shape_color:  # 形状+颜色模式：按亮度给同类物体排序
            for shape_id in range(len(CLASSES)):  # 遍历形状
                entries = [  # 该形状的可见实体与检测
                    (entity_id, detection)  # 实体编号与检测
                    for entity_id, detection in self.opening_objects.items()  # 遍历可见物体
                    if detection.class_id == shape_id  # 限定该形状
                ]
                entries.sort(key=lambda item: item[1].value)  # 亮度从低到高（深→浅）
                for slot, (entity_id, detection) in enumerate(entries):  # 分配槽位
                    if slot >= self.instances_per_class:  # 超出 3 个槽
                        break  # 忽略
                    self.entity_slot[entity_id] = slot  # 实体→槽位
                    self.slot_value[(shape_id, slot)] = detection.value  # 记录亮度
        state = self.obs["state"]["manipulator"]  # 读取机械臂状态
        self.home = state["eef_pos"].flatten().clone()  # 记录初始末端位置
        self.home_quat = state["eef_quat"].flatten().clone()  # 记录初始末端姿态
        self.quat = self.home_quat  # 当前目标姿态
        self.arm, self.link = act.wrist_model(env)  # 构建逆运动学模型
        self.home_qpos = self.arm.get_qpos().flatten().clone()  # 记录开局关节角（关节空间回退用）
        self.opened_hand = torch.tensor(  # 张开手型（观测/搜索用）
            named_hand_targets(joint_names(env.robot.hand_ent), closed=False),  # 按关节顺序取张开手型
            device=env.device,  # 设备
        )
        self.low, self.high = (  # 构造动作上下界
            torch.as_tensor(v, device=env.device) for v in (env.action_space.low, env.action_space.high)  # 逐项转为张量
        )  # 动作上下界张量
        self.target_centers = {}  # 分类区中心坐标
        self.entities = {entity.idx: entity for entity in env.objects}  # 实体索引映射
        self.labels = {  # 构造实体标签字典
            entity.idx: (  # 实体标签
                combo_tag(  # ASCII 短标签
                    index // self.instances_per_class,  # 形状编号
                    self.entity_slot.get(entity.idx, index % self.instances_per_class),  # 该实体的槽位
                )
                if self.shape_color else  # 形状+深浅模式
                f"{index // self.instances_per_class + 1}-{index % self.instances_per_class + 1}"  # 旧流程标签
            )
            for index, entity in enumerate(env.objects)  # 遍历环境物体
        }  # 为每个实体生成标签
        self.initial_positions = [entity.get_pos().cpu().tolist() for entity in env.objects]  # 记录初始位置
        self.initial_class = {entity_id: detection.class_id
                              for entity_id, detection in self.opening_objects.items()}
        self.initial_hue = {entity_id: float(getattr(detection, "hue", -1.0))
                            for entity_id, detection in self.opening_objects.items()}

    def detect(self, hue_hint=None):  # 渲染并检测目标
        self.obs["cameras"] = self.env.camera_sys.render_all()  # 渲染全部相机
        frames = self.obs["cameras"][act.CAMERA_NAME]
        if hue_hint is not None and self.shape_color:
            from dexsuite.environments.single.sorting.perception import perceive_shape_shade
            camera = self.camera
            return perceive_shape_shade(frames["rgb"].cpu().numpy(), frames["depth"].cpu().numpy(),
                                        camera.intrinsics, camera.extrinsics, near=camera.near, far=camera.far,
                                        table_z=self.env.table_z, hue_hint=float(hue_hint))
        return act._detect(self.obs, self.camera, shape_color=self.shape_color, table_z=self.env.table_z)[1]  # 返回检测结果

    def reveal(self):  # 抬高机械臂清空视野，便于重新检测
        """抬高观察位；返回 True 仅当末端真的到达抬高目标（真实契约，不把「调用过」当成功）。"""
        target = self.home.clone()  # 从 home 位置出发
        target[2] = float(self.home[2]) + 0.15  # 抬高 15 cm
        qpos = act.solve(self.arm, self.link, self.home_quat, self.arm.get_qpos().flatten(), target)  # IK 求高位
        if qpos is None:  # 求不到则放弃
            self.reveal_stats.append({"ok": False, "ik_failed": True, "reason": "ik_failed"})
            return False
        start = self.arm.get_qpos().flatten().clone()  # 当前关节角
        steps = 30  # 升臂步数
        targets = [start.lerp(qpos, act.smooth(i / steps)) for i in range(1, steps + 1)]  # 平滑升臂
        self.execute_joint(targets, self.opened_hand, 0, 0)  # 关节空间执行
        eef_error = float((self.wrist() - target).norm())  # 末端位置误差（不是关节角误差）
        ok = eef_error <= CLEARANCE_TOL_M  # 确认清障动作真的到位
        self.reveal_stats.append({"ok": ok, "ik_failed": False, "eef_error_m": eef_error})
        return ok

    def associated_objects(self, objects):  # 将视觉记录关联到仿真实体
        """只在可见时将视觉记录关联到仿真验收实体。"""  # 格式化文本片段
        observed = {}  # 初始化关联结果
        for item in objects:  # 遍历检测项
            if item.position_m is not None and (entity := match_reference(self.env, item)) is not None:  # 可见且匹配到实体
                observed[entity.idx] = item  # 记录关联
        return observed  # 返回关联结果

    def recovery_entity_match(self, detection):
        """跨类别恢复专用关联：只有最近实体唯一且距离不超过 20mm 才接受。"""
        if detection.position_m is None:
            return None, None, None
        point = torch.as_tensor(detection.position_m, device=self.env.device)
        ranked = sorted(
            (float(torch.linalg.vector_norm(entity.get_pos() - point)), entity.idx)
            for entity in self.env.objects
        )
        if not ranked or ranked[0][0] > 0.02:
            return None, ranked[0][0] if ranked else None, ranked[1][0] if len(ranked) > 1 else None
        second = ranked[1][0] if len(ranked) > 1 else float("inf")
        if second - ranked[0][0] < 0.01:
            return None, ranked[0][0], second
        return ranked[0][1], ranked[0][0], second

    def appearance_matches(self, detections, pending, claimed=()):
        """纯视觉身份关联：用开局色调+亮度指纹做一对一匹配，不读取实体位姿。

        只认领同时满足以下条件的检测：对目标实体是最优且领先足够大、
        对任何其他未完成实体也明显更不像、且没有被已可见物体占用。
        """
        if not pending or not detections:
            return {}
        def cost(entity_id, item):
            hue = float(self.initial_hue[entity_id])
            value = float(self.opening_objects[entity_id].value)
            delta_h = abs(item.hue - hue)
            delta_h = min(delta_h, 180.0 - delta_h)
            return delta_h + abs(float(item.value) - value) / 4.0, delta_h, abs(float(item.value) - value)

        accepted, used = {}, set(claimed)
        for entity_id in pending:
            ranked = sorted((cost(entity_id, item)[0], idx) for idx, item in enumerate(detections))
            if not ranked:
                continue
            best_cost, idx = ranked[0]
            if idx in used:
                continue
            if len(ranked) > 1 and ranked[1][0] - best_cost < 8.0:
                continue
            rival = min((cost(other, detections[idx])[0] for other in pending if other != entity_id),
                        default=float("inf"))

            if rival - best_cost < 8.0:
                continue
            total, delta_h, delta_v = cost(entity_id, detections[idx])
            if delta_h > 25.0 or delta_v > 60.0:
                continue
            accepted[entity_id] = (detections[idx], total, delta_h, delta_v)
            used.add(idx)
        return accepted

    def plan(self, commands, qpos):  # 对指令序列求逆运动学
        planned = []  # 初始化规划列表
        for command in commands:  # 遍历指令
            solved = act.solve(self.arm, self.link, self.quat, qpos, command.wrist)  # 求解关节位置
            if solved is None:  # 求解失败
                if command.optional:  # 插值点不可达则跳过
                    continue  # 不视为整体失败
                self.failed_stage = command.stage  # 记录失败阶段
                return None  # 返回空
            qpos = solved  # 更新关节解
            planned.append((command, qpos))  # 追加规划项
        return planned  # 返回规划结果

    def placement(self, entity, class_id, slot=None):  # 评估物体放置状态
        shape_color_slot = self.shape_color and slot is not None  # 是否颜色槽级判定
        if shape_color_slot:  # 形状+颜色模式：按颜色槽判定
            physical_center = np.asarray(self.slot_centers[class_id][slot], dtype=float)[:2]  # 颜色槽中心（二维）
            extents = SLOT_EXTENTS  # 颜色槽尺寸
        else:  # 旧流程：按整个形状区判定
            physical_center = self.env.targets[class_id].get_pos().cpu().numpy()[:2]  # 分类区物理中心（二维）
            extents = self.env.target_extents  # 区域尺寸
        bounds = entity.get_AABB().cpu().numpy()  # 物体包围盒
        velocity = entity.get_vel().cpu().numpy()  # 物体速度
        contacts = grasp_contacts(self.env.robot.hand_ent, entity)  # 手部接触信息
        object_xy = entity.get_pos().cpu().numpy()[:2]  # 物体中心（二维）
        if shape_color_slot:  # 颜色槽：按物体中心判定
            placed = placed_center_in_slot(  # 中心容差判定
                bounds, velocity, contacts, object_xy, physical_center, extents, self.env.table_z,
            )
        else:  # 旧流程：整包围盒判定
            placed = placed_in_zone(  # 包围盒判定
                bounds, velocity, contacts, physical_center, extents, self.env.table_z,
            )
        return {  # 返回字典
            "position_m": entity.get_pos().cpu().tolist(), "velocity_mps": velocity.tolist(),  # 位置与速度
            "bounds_m": bounds.tolist(), "target_center_xy_m": physical_center.tolist(),  # 包围盒与目标中心
            "hand_contact_bits": contacts,  # 接触位
            "placed": placed,  # 是否稳定处于目标区域
        }  # 返回放置状态字典

    def wrist(self):  # 读取当前手腕位置
        return self.obs["state"]["manipulator"]["eef_pos"].flatten().clone()  # 返回末端位置

    def grasp_commands(self, detection, yaw_deg):  # 生成抓取与放置指令
        class_id = detection.class_id  # 读取类别
        origin = act.visual_origin(self.env, detection.position_m, class_id)  # 计算视觉原点
        approach_start = self.wrist()  # 读取接近起点
        prediction = self.predictions[class_id]  # 取该类别预测
        yaw = math.radians(yaw_deg)  # 角度转弧度
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)  # 计算余弦与正弦
        rotation = prediction.new_tensor(((cos_yaw, -sin_yaw, 0), (sin_yaw, cos_yaw, 0), (0, 0, 1)))  # 构造绕 Z 旋转矩阵
        self.quat = quat_mul_wxyz_torch(yaw_quat_wxyz_torch(prediction.new_tensor(yaw)), self.home_quat)  # 更新目标姿态
        commands = [  # 指令列表
            Command(PHASES[phase], rotation @ row[:3] + act.blend_origin(approach_start, origin, phase, progress),  # 构造抓取指令
                    row[3:])  # 构造单条抓取指令
            for row, (phase, progress) in zip(prediction, act.SCHEDULE, strict=True)  # 按阶段与进度配对
        ]  # 生成全部抓取指令
        # 抬升阶段每步插值一条中间指令，把抬升速度降为一半，避免物体被甩动。
        refined = []  # 细分后的指令
        previous = None  # 上一条原始指令
        for command in commands:  # 遍历原始指令
            if command.stage == "抬升" and previous is not None and previous.stage == "抬升":  # 抬升段内部
                refined.append(Command(  # 插入中点指令
                    command.stage,  # 阶段名
                    previous.wrist.lerp(command.wrist, 0.5),  # 腕部中点
                    previous.fingers.lerp(command.fingers, 0.5),  # 手指中点
                    optional=True,  # 插值点可跳过
                ))
            refined.append(command)  # 保留原指令
            previous = command  # 更新上一条
        commands = refined  # 使用细分后的指令
        contact_wrist = next(command.wrist for command in commands if command.stage == "闭合")  # 取闭合阶段手腕
        return commands, origin - contact_wrist  # 返回指令与物体相对偏移

    def place_commands(self, class_id, slot, lifted, offset, fingers, opened):  # 生成搬运与放置指令
        dest = torch.as_tensor(slot, dtype=lifted.dtype, device=self.env.device).clone()  # 目标落点张量
        dest[2] = max(float(dest[2]), self.env.table_z) + CLASSES[class_id].height / 2 + RELEASE_CLEARANCE_M  # 计算释放高度
        release = dest - offset  # 释放时手腕位置
        above_start = lifted.clone()  # 抬升起点
        above_start[2] = max(CARRY_WRIST_Z, float(lifted[2]))  # 抬高到搬运高度
        above_dest = release.clone()  # 落点上方的目标
        above_dest[2] = above_start[2]  # 与抬升高度一致
        distance = (above_dest[:2] - above_start[:2]).norm().item()  # 水平搬运距离
        half = fingers.lerp(opened, 0.5)  # 松手中点：先半开再全开，减小回弹
        return [  # 返回列表
            *segment("抬高避障", lifted, above_start, fingers, 24),  # 抬高段
            *segment("搬运到分类区", above_start, above_dest, fingers, max(25, math.ceil(distance / 0.006))),  # 水平搬运段
            *segment("下降至落点", above_dest, release, fingers, 32),  # 下降段
            *segment("松手放置", release, release, fingers, 12, final_fingers=half),  # 半开松手段
            *segment("完全松手", release, release, half, 14, final_fingers=opened),  # 全开松手段
            *segment("放置静置", release, release, opened, 20),  # 静置段（加长以稳定落位）
            *segment("抬手撤离", release, above_dest, opened, 28),  # 撤离段
            *segment("返回观察位", above_dest, self.home, opened, 48),  # 返回观察位段
        ]  # 返回完整放置指令序列

    def execute(self, planned, class_id, slot, *, entity=None, color_id=None):  # 执行规划指令序列
        samples = []  # 采样记录
        stage = None  # 当前阶段
        for command, nominal in planned:  # 遍历规划项
            if stage != command.stage:  # 阶段变化
                stage = command.stage  # 更新当前阶段
                if self.capture:  # 有录像器
                    self.capture.set_stage(stage, class_id, slot, color_id)  # 更新录像标题
            # 用实测关节状态更新逆运动学，保留提前验证过的关节解作局部回退。
            qpos = act.solve(self.arm, self.link, self.quat, self.arm.get_qpos().flatten(), command.wrist)  # 实时求解关节
            if qpos is None:  # 求解失败
                qpos = nominal  # 回退到预验证解
            action = torch.cat((qpos, command.fingers)).clamp(self.low, self.high)  # 拼接并裁剪动作
            self.obs, _, terminated, truncated, _ = self.env.step(action, render_cameras=False)  # 执行一步
            self.steps += 1  # 步计数加一
            if self.capture:  # 有录像器
                self.capture.frame()  # 写入一帧
            if entity is not None:  # 需要采样物体状态
                samples.append({  # 追加采样记录
                    "stage": stage, "position_m": entity.get_pos().cpu().tolist(),  # 阶段与位置
                    "contacts": grasp_contacts(self.env.robot.hand_ent, entity),  # 接触信息
                })  # 追加采样
            if terminated.item() or truncated.item():  # 回合提前结束
                raise RuntimeError("分类回合在轨迹执行过程中提前结束。")  # 抛出错误
        return samples  # 返回采样

    def execute_joint(self, targets, opened, class_id, slot, color_id=None):  # 关节空间直接执行（无需 IK）
        stage = "关节空间返回观察位"  # 固定阶段名
        if self.capture:  # 有录像器
            self.capture.set_stage(stage, class_id, slot, color_id)  # 更新标题
        for qpos in targets:  # 逐步执行关节目标
            action = torch.cat((qpos, opened)).clamp(self.low, self.high)  # 拼接手臂与手指动作并裁剪
            self.obs, _, terminated, truncated, _ = self.env.step(action, render_cameras=False)  # 执行一步
            self.steps += 1  # 步计数加一
            if self.capture:  # 有录像器
                self.capture.frame()  # 写入一帧
            if terminated.item() or truncated.item():  # 回合提前结束
                raise RuntimeError("分类回合在关节空间恢复过程中提前结束。")  # 抛出错误

    def recover(self, opened, class_id, slot, color_id=None):  # 失败后返回观察位
        """返回观察位；只有关节真的回到 home 位且手张开，才算恢复成功。"""
        wrist = self.wrist()  # 当前手腕位置
        upper = wrist.clone()  # 抬高目标
        upper[2] = max(float(wrist[2]), CARRY_WRIST_Z)  # 至少抬到搬运高度
        commands = [  # 指令列表
            *segment("失败后松手", wrist, wrist, opened, 12),  # 松手段
            *segment("失败后撤离", wrist, upper, opened, 26),  # 撤离线
            *segment("返回观察位", upper, self.home, opened, 48),  # 返回观察位
        ]  # 组装恢复指令
        planned = self.plan(commands, self.arm.get_qpos().flatten())  # 规划恢复轨迹
        if planned is not None:  # IK 规划成功
            self.execute(planned, class_id, slot, color_id=color_id)  # 执行恢复轨迹
            # 判据用末端位置误差：同一 home 位姿可能对应不同关节分支，关节角相等不是必要条件。
            error = float((self.wrist() - self.home).norm())
            ok = error <= CLEARANCE_TOL_M
            self.recover_stats.append({"ok": ok, "mode": "planned", "eef_error_m": error,
                                       "gated": bool(self.recovery)})
            # 只有恢复模式才用真实到位判据；bc 对照组保持原版「执行过即算返回观察位」，
            # 这样两边唯一的差别就是恢复策略本身，而不是顺带修了基线的记账。
            return ok if self.recovery else True
        # IK 失败时退化为关节空间插值回开局位形，保证总能离开现场。
        start = self.arm.get_qpos().flatten().clone()  # 当前关节角
        steps = 60  # 回退步数
        targets = [start.lerp(self.home_qpos, act.smooth(i / steps)) for i in range(1, steps + 1)]  # 平滑插值
        self.execute_joint(targets, opened, class_id, slot, color_id)  # 执行关节空间回退
        error = float((self.wrist() - self.home).norm())
        ok = error <= CLEARANCE_TOL_M
        self.recover_stats.append({"ok": ok, "mode": "joint_space", "eef_error_m": error,
                                   "gated": bool(self.recovery)})
        return ok if self.recovery else True

    def attempt(self, detection, entity, place, slot, previous_failures, visible=frozenset()):  # 尝试抓取并放置一个物体
        class_id = detection.class_id  # 读取形状类别
        color_id = slot if self.shape_color else None  # 形状+深浅模式：区内槽位即深浅编号
        failures = {}  # 失败阶段记录
        candidates = YAW_OPTIONS if self.fixed_yaw is None else (self.fixed_yaw,)
        if self.yaw_selector is not None and not self.recovery:
            first = self.yaw_selector(detection, class_id)
            candidates = (first,) + tuple(y for y in candidates if y != first)
        # 恢复模式把实测得到的顺序（0 → +35 → -35）排到最前，**但保留完整的 IK 回退表**：
        # 只按顺序尝试前三个角度会把 9 个候选砍成 3 个，让本该可达的构件变成「轨迹不可达」。
        # 非恢复模式保持原版轮转，作为对照组的诚实基线。
        if self.recovery:
            # 本轮想用哪个角度，由 retry_index 显式决定（0° → +35° → −35°），
            # 不能靠「tried 集合排序」间接决定：那样在 0° 始终可规划时，
            # 每次重试又会回到 0°，实测 3 次重试全走 0°，等于白付重试代价。
            preferred = self.yaw_selector(detection, class_id) if self.yaw_selector else None
            # 前三次用实测最优序 0 → +35 → −35（3 次尝试 270/300）；
            # 之后重复单次最优的 +35°（−35° 单次只有 217/300，不适合当常驻重试角）。
            intended = preferred if preferred is not None else (
                RETRY_YAW_ORDER[previous_failures] if previous_failures < len(RETRY_YAW_ORDER) else 35)
            # 意图角度排第一；其余候选**保留为 IK 回退**（不可达时还能换姿态），
            # 但已经试过的排到最后，避免反复撞同一个姿态。
            tried = self.tried.get(entity.idx, set())
            rest = tuple(a for a in candidates if a != intended)
            yaw_order = (intended,) + tuple(sorted(rest, key=lambda angle: angle in tried))
        else:
            yaw_order = candidates[previous_failures:] + candidates[:previous_failures]
        decision = {"entity_id": int(entity.idx), "preferred_yaw_deg": int(yaw_order[0]),
                    "intended_yaw_deg": int(yaw_order[0]),
                    "tried_angles_deg": [], "selected_yaw_deg": None, "fallback_count": 0,
                    "retry_index": int(previous_failures),
                    "visible_at_attempt": bool(entity.idx in visible),
                    "source_visual_m": list(detection.position_m) if detection.position_m else None}
        if self.capture is not None:
            self.capture.yaw_label = f"首选 {yaw_order[0]:+d}°  |  规划中"
        if (self.arm.get_qpos().flatten() - self.home_qpos).abs().max() > 0.05:  # 关节角偏离规范 home
            opened0 = self.grasp_commands(detection, yaw_order[0])[0][0].fingers  # 张开手型
            start = self.arm.get_qpos().flatten().clone()  # 当前关节角
            steps = 40  # 回位步数
            targets = [start.lerp(self.home_qpos, act.smooth(i / steps)) for i in range(1, steps + 1)]  # 平滑回 home
            self.execute_joint(targets, opened0, class_id, slot, color_id)  # 关节空间归位
        for yaw in yaw_order:  # 遍历偏航候选
            decision["tried_angles_deg"].append(int(yaw))
            commands, offset = self.grasp_commands(detection, yaw)  # 生成抓取指令
            opened = commands[0].fingers  # 初始手指开度
            end = commands[-1]  # 抓取末指令
            deliver = self.place_commands(class_id, place, end.wrist, offset, end.fingers, opened)  # 生成放置指令
            grasp_plan = self.plan(commands, self.arm.get_qpos().flatten())  # 规划抓取
            deliver_plan = None if grasp_plan is None else self.plan(deliver, grasp_plan[-1][1])  # 规划放置
            if deliver_plan is not None:  # 两段均可达
                decision["selected_yaw_deg"] = int(yaw)
                decision["fallback_count"] = len(decision["tried_angles_deg"]) - 1
                break  # 退出偏航循环
            failures[yaw] = self.failed_stage  # 记录该偏航失败阶段
        else:  # 所有偏航均不可达
            # 规划失败本身不代表恢复成功；只有 recover() 真的回到观察位才算 recovered。
            recovered = self.recover(self.grasp_commands(detection, yaw_order[0])[0][0].fingers,
                                     class_id, slot, color_id)
            return {"reason": "抓取或放置轨迹不可达", "success": False, "recovered": recovered,
                    "failure_stage": "planning",  # 明确标成规划失败，别和抓取失败混在一起
                    "failed_stages_by_yaw": failures, "yaw_decision": decision}
        initial_z = float(entity.get_pos()[2])  # 物体初始高度
        if self.capture:  # 有录像器
            self.capture.yaw_label = f"首选 {yaw_order[0]:+d}°  |  执行 {yaw:+d}°"
            self.capture.set_stage("视觉识别", class_id, slot, color_id)  # 更新标题
            self.capture.frame(repeat=14)  # 重复写入识别帧
        grasp = self.execute(grasp_plan, class_id, slot, entity=entity, color_id=color_id)  # 执行抓取
        heights = [row["position_m"][2] - initial_z for row in grasp[-HOLD_STEPS:]]  # 末尾抬升高度
        hold = longest_stable_hold(heights, [row["contacts"] for row in grasp[-HOLD_STEPS:]])  # 计算稳定保持步数
        result = {"lift_hold_steps": hold, "grasp_samples": grasp, "wrist_yaw_deg": yaw,  # 构造抓取结果
                  "preferred_yaw_deg": yaw_order[0], "intended_yaw_deg": decision.get("intended_yaw_deg"),  # 记录意向角
                  "yaw_decision": decision,  # 决策记录必须挂在每条真实尝试上，否则 yaw_decisions 永远为空
                  "failed_stages_by_yaw": failures}  # 构造基础结果
        if hold < HOLD_STEPS:  # 抓取不稳定
            return {**result, "reason": "抬升或对指接触未达到搬运条件", "success": False,  # 构造抓取失败结果
                    "recovered": self.recover(opened, class_id, slot, color_id)}  # 返回抓取失败
        samples = self.execute(deliver_plan, class_id, slot, entity=entity, color_id=color_id)  # 执行放置
        placed = self.placement(entity, class_id, slot)  # 评估放置结果
        transport = [row for row in samples if row["stage"] in ("抬高避障", "搬运到分类区")]  # 搬运阶段采样
        carry_min = min(row["position_m"][2] - initial_z for row in transport)  # 搬运最低抬升
        xy_travel = float(np.linalg.norm(  # 计算水平位移
            np.subtract(transport[-1]["position_m"][:2], grasp[-1]["position_m"][:2]),  # 末次搬运与抓取的水平差
        ))  # 水平位移
        carried = carry_min >= act.LIFT_HEIGHT_M and xy_travel > 0.003  # 是否成功搬运
        reason = None if carried and placed["placed"] else (  # 判定失败原因
            "物体在搬运中掉落或未完成水平移动" if not carried else "撤手后物体未稳定完整落入对应色块"  # 选择失败原因文本
        )  # 失败原因
        return {**result, "success": reason is None, "reason": reason, "recovered": True,  # 构造完整结果
                "failure_stage": None if reason is None else "placement",  # 成功则无失败阶段
                "carried": carried, "carry_min_lift_m": carry_min, "horizontal_travel_m": xy_travel,  # 记录搬运指标
                "drop_slot_visual_m": list(place), "carry_samples": samples, "final": placed}  # 返回完整结果

    def run(self, *, overview=None):  # 运行整轮分类
        marks = {}  # 可见物体标记
        visible = remember_visible_objects(marks, self.opening_objects)  # 记忆开局可见物体
        object_labels = [(self.labels[key], item) for key, item in sorted(marks.items())]  # 物体标签列表
        if self.shape_color:  # 形状+颜色模式：目标来自环境槽位
            self.target_centers = {  # 每个形状区中心（两槽均值）
                shape_id: np.mean([slot[:2] for slot in self.slot_centers[shape_id]], axis=0).tolist()  # 槽中心均值（列表便于序列化）
                for shape_id in self.slot_centers  # 遍历形状
            }
            target_labels = []  # 色槽不画视觉框
        else:  # 旧流程
            target_marks = self.opening_targets  # 目标标记
            self.target_centers = {i: item.position_m for i, item in target_marks.items()}  # 记录目标中心
            target_labels = [(f"T{key + 1}", item) for key, item in sorted(target_marks.items())]  # 目标标签列表
        opening = {  # 构造开局记录
            "step": self.steps, "resolution": list(self.camera.res),  # 步数与分辨率
            "camera_position_m": self.camera.pos.tolist(), "camera_lookat_m": self.camera.lookat.tolist(),  # 相机位姿
            "true_slots": [int(v) for v in self.env.object_slots] if self.shape_color else [], "layout_seed": self.layout_seed, "layout_samples": self.opening_samples,  # 布局种子与采样
            "objects": [{"label": label, "class_id": item.class_id,  # 物体检测条目
                         "color_id": getattr(item, "color_id", 0),  # 颜色编号
                         "hue": getattr(item, "hue", -1.0),  # 开局颜色色调用于恢复观测
                         "position_m": item.position_m, "bbox_px": item.bbox_px}  # 物体位置与检测框
                        for label, item in object_labels],  # 物体检测信息
            "targets": (  # 目标检测条目
                [  # 形状+颜色模式：直接列出色槽实体
                    {"label": combo_label(shape_id, local),  # 槽标签（深/中/浅）
                     "class_id": shape_id,  # 形状
                     "color_id": local,  # 深浅槽位编号
                     "position_m": self.slot_centers[shape_id][local].tolist(),  # 槽中心
                     "bbox_px": None}  # 无视觉框
                    for shape_id in self.slot_centers  # 遍历形状
                    for local in range(self.instances_per_class)  # 遍历该形状的 3 个颜色槽
                ] if self.shape_color else  # 新流程
                [{"label": label, "class_id": item.class_id,  # 旧流程：目标检测条目
                  "position_m": item.position_m, "bbox_px": item.bbox_px}  # 物体位置与检测框
                 for label, item in target_labels]  # 目标检测信息
            ),  # 结束目标列表
        }  # 构建开局记录
        if overview is not None:  # 需要保存示意图
            save_opening_image(overview, self.opening_rgb, object_labels + target_labels)  # 保存开局图
            opening["image"] = overview.name  # 记录图片名
        if len(marks) != self.total_objects or len(self.target_centers) != len(CLASSES):  # 识别不完整
            return {"success": False, "reason": "开局采样未能定位全部物体与三个色块", "attempts": [], "final": [],  # 返回开局失败结果
                    "steps": self.steps, "opening_marks": opening, "events": [], "slot_order_ok": False, "initial_positions_m": self.initial_positions, "target_centers_visual_m": self.target_centers}  # 返回失败
        # 从正 Y 端开始装填，给后续落点下方的手腕留出空间。
        if self.shape_color:  # 形状+颜色模式：直接使用环境中的色槽中心
            slots = {  # 每个形状的颜色槽序列
                shape_id: [self.slot_centers[shape_id][color_id]  # 颜色槽中心
                           for color_id in range(self.instances_per_class)]  # 遍历颜色
                for shape_id in self.slot_centers  # 遍历形状
            }
        else:  # 旧流程：由区域中心推算落点
            slots = {i: placement_slots(p, instances=self.instances_per_class)[::-1]  # 生成各类别落点序列
                     for i, p in self.target_centers.items()}  # 生成各类别落点序列
        self.slot_centers = slots  # 记录落点中心供放置判定使用
        used_slots = Counter()  # 已用落点计数
        self.tried = {}
        events = []
        failures = Counter()  # 物体失败计数
        completed = set()  # 已完成物体集合
        attempts = []  # 尝试记录
        reason = None  # 失败原因
        while len(completed) < self.total_objects:  # 直到所有物体完成
            if self.steps or (self.recovery and attempts):  # 零步规划失败也要重新观测
                objects, _ = self.detect()  # 重新检测
                visible = remember_visible_objects(marks, self.associated_objects(objects))  # 更新可见标记
                hidden_failed = any(  # 有失败过且当前不可见的物体
                    key not in completed and failures[key] > 0 and key not in visible  # 判断条件
                    for key in marks  # 遍历已知物体
                )
                if hidden_failed:  # 先升臂清空视野再检测
                    cleared = self.reveal()  # 升臂（返回真实到位结果）
                    objects, _ = self.detect()  # 重新检测
                    visible = remember_visible_objects(marks, self.associated_objects(objects))  # 更新可见标记
                    hidden_ids = [key for key in marks if key not in completed and failures[key] > 0 and key not in visible]
                    appearance = {}
                    if self.recovery_appearance and hidden_ids:
                        seen = [item for item in objects if item.position_m is not None]
                        # A detection already explained by a visible entity must not be
                        # reassigned to a hidden one.
                        claimed = {idx for idx, item in enumerate(seen)
                                   if (owner := match_reference(self.env, item)) is not None
                                   and owner.idx in visible}
                        appearance = self.appearance_matches(seen, set(hidden_ids), claimed=claimed)
                    for key in hidden_ids:
                        if key in appearance:
                            item, total, delta_h, delta_v = appearance[key]
                            restored = replace(item, class_id=self.initial_class.get(key, item.class_id))
                            marks[key] = restored
                            visible.add(key)
                            events.append(dict(step=self.steps, event="appearance_refound", entity=int(key),
                                               observed_class=int(item.class_id),
                                               restored_class=int(restored.class_id),
                                               position_m=item.position_m, bbox_px=item.bbox_px,
                                               hue_error=delta_h, value_error=delta_v, match_cost=total))
                            self.recovery_probe_log.append(dict(step=self.steps, entity=int(key),
                                                                event="appearance_refound", cost=total,
                                                                hue_error=delta_h, value_error=delta_v,
                                                                position_m=item.position_m))
                            continue
                        if self.recovery_identity:
                            known = []
                            for item in objects:
                                entity_id, distance, second = self.recovery_entity_match(item)
                                if entity_id == key:
                                    known.append((item, distance, second))
                            if len(known) == 1 and self.initial_class.get(key) is not None:
                                item, distance, second = known[0]
                                restored = replace(item, class_id=self.initial_class[key])
                                marks[key] = restored
                                visible.add(key)
                                probe = {"step": self.steps, "entity": int(key), "event": "geometry_refound",
                                         "observed_class": int(item.class_id), "restored_class": int(restored.class_id),
                                         "position_m": item.position_m, "bbox_px": item.bbox_px,
                                         "distance_m": distance, "second_distance_m": second}
                                self.recovery_probe_log.append(probe)
                                events.append(dict(step=self.steps, event="geometry_refound", entity=int(key),
                                                   observed_class=int(item.class_id),
                                                   restored_class=int(restored.class_id),
                                                   position_m=item.position_m, bbox_px=item.bbox_px,
                                                   distance_m=distance, second_distance_m=second))
                                continue
                        hint = getattr(marks[key], "hue", -1.0)
                        if hint < 0:
                            continue
                        probe = {"step": self.steps, "entity": int(key), "opening_hue": float(hint),
                                 "opening_value": float(marks[key].value), "per_hue": []}
                        candidates = []
                        for probe_hue in range(0, 180, 10):
                            recovered, _ = self.detect(hue_hint=probe_hue)
                            hue_items = []
                            for item in recovered:
                                if item.class_id != marks[key].class_id:
                                    continue
                                distance = float(np.linalg.norm(np.asarray(item.position_m) -
                                                                np.asarray(self.entities[key].get_pos().cpu().numpy())))
                                value_error = abs(float(item.value) - float(marks[key].value))
                                matched = self.associated_objects([item]).get(key) is not None
                                hue_items.append({"bbox_px": item.bbox_px, "position_m": item.position_m,
                                                  "distance_to_entity_m": distance, "value_error": value_error,
                                                  "associated": matched})
                                if matched and value_error <= 35.0:
                                    candidates.append((value_error, probe_hue, item))
                            probe["per_hue"].append({"hue": probe_hue, "detections": hue_items})
                        self.recovery_probe_log.append(probe)
                        if candidates:
                            _, probe_hue, found = min(candidates, key=lambda row: row[0])
                            value_error = abs(float(found.value) - float(marks[key].value))
                            marks[key] = found
                            visible.add(key)
                            probe["accepted"] = {"hue": int(probe_hue), "position_m": found.position_m,
                                                 "bbox_px": found.bbox_px, "value_error": value_error}
                            events.append(dict(step=self.steps, event="hue_refound", entity=int(key),
                                               opening_hue=float(hint), probe_hue=int(probe_hue),
                                               value_error=value_error,
                                               position_m=found.position_m, bbox_px=found.bbox_px))
                    events.append(dict(step=self.steps, event="reveal", clear_ok=bool(cleared),
                                       still_hidden=[int(k) for k in marks
                                                     if k not in completed and k not in visible]))
            if self.recovery:
                # 只有「已经失败过、准备用失效缓存坐标重试」的物体才需要判丢失。
                # 还没轮到的物体被机械臂挡住属于正常遮挡，不能算丢失（否则会误伤好件）。
                # 丢失状态不是永久黑名单：后来独立观测又看到它，就解除封锁并清空计数。
                for key in set(marks) - completed:
                    if key in visible:
                        self.miss_counts[key] = 0
                        if key in self.lost_entities:
                            self.lost_entities.discard(key)
                            events.append(dict(step=self.steps, event="refound", entity=int(key)))
                        continue
                    if failures[key] <= 0:
                        continue
                    self.miss_counts[key] = self.miss_counts.get(key, 0) + 1
                    if self.miss_counts[key] >= LOST_AFTER_MISSES and key not in self.lost_entities:
                        events.append(dict(step=self.steps, event="lost", entity=int(key),
                                           misses=self.miss_counts[key]))
                        self.lost_entities.add(key)
            remaining = {item: key for key, item in marks.items()  # 筛选待处理物体
                         if key not in completed and failures[key] < MAX_ATTEMPTS_PER_OBJECT
                         and key not in self.lost_entities}  # 丢失实体本轮不再用旧坐标重试
            if self.recovery:
                # 盲重试预算：每个物体最多用旧缓存坐标抓 MAX_BLIND_RETRIES 次。
                # 可见时立刻把预算清零，所以「看得到就重试用满」不会被误伤。
                blocked = [key for key in remaining.values()
                           if key not in visible and self.blind_used.get(key, 0) >= MAX_BLIND_RETRIES]
                if blocked:
                    events.append(dict(step=self.steps, blocked=[int(k) for k in blocked]))
                    remaining = {item: key for item, key in remaining.items() if key not in blocked}
                    if not remaining and len(completed) < self.total_objects:
                        # 只跳过当前这一轮：后续循环还会重新检测、重新评估，不是一次性判死。
                        break
            chosen = None  # 选中的检测
            if self.shape_color:  # 形状+颜色模式：按形状优先、颜色槽顺序选择
                for shape_id in (1, 0, 2):  # 形状优先级
                    for slot in range(self.instances_per_class):  # 该形状的 3 个深浅槽位
                        if used_slots.get((shape_id, slot)):  # 该槽位已占用
                            continue  # 跳过
                        candidates = [  # 该形状、该槽位的候选检测
                            detection for detection, entity_id in remaining.items()  # 遍历剩余物体（检测→实体）
                            if (detection.class_id == shape_id or
                                ((self.recovery_identity or self.recovery_appearance)
                                 and self.initial_class.get(entity_id) == shape_id))  # 仅实验时允许恢复已知形状
                            and self.entity_slot.get(entity_id) == slot  # 深浅排序槽位匹配
                        ]
                        if candidates:  # 有候选
                            detection = candidates[0]  # 取第一个
                            entity_id = remaining[detection]
                            shape_id = self.initial_class.get(entity_id, detection.class_id)
                            chosen = (detection, self.entities[entity_id], shape_id, slot, slot)  # 绑定检测、实体与槽
                            break  # 退出槽位循环
                    if chosen:  # 已选中
                        break  # 退出形状循环
            else:  # 旧流程：只按形状类别选择
                for class_id in (1, 0, 2):  # 按类别优先级选择
                    if used_slots[class_id] == self.instances_per_class:  # 该类别落点已满
                        continue  # 跳过
                    ranked = rank_detections(remaining, class_id)  # 对该类别排序
                    if ranked:  # 有候选
                        detection = ranked[0]  # 取最优检测
                        chosen = (detection, self.entities[remaining[detection]])  # 绑定检测与实体
                        break  # 退出选择
            if chosen is None:  # 无可用物体
                if reason is None:  # 尚未记录失败原因
                    reason = "剩余物体没有有效视觉记录或已用尽重试次数"  # 记录原因
                break  # 退出循环
            if self.shape_color:  # 形状+颜色模式
                detection, entity, class_id, slot, color_id = chosen  # 解包选择（slot 为区内编号，color_id 为全局颜色）

            else:  # 旧流程
                detection, entity = chosen  # 解包选择
                class_id = detection.class_id  # 类别
                color_id = None  # 无颜色维度
                slot = used_slots[class_id]  # 当前落点索引
            record = self.attempt(detection, entity, slots[class_id][slot], slot, failures[entity.idx], visible)  # 尝试一次
            record.update(class_id=class_id, color_id=color_id, entity_id=entity.idx, slot=slot,  # 补充尝试记录
                          source_visual_m=detection.position_m, source_mark=self.labels[entity.idx],  # 记录视觉来源
                          source_from_cache=entity.idx not in visible)  # 补充记录信息
            if record.get('wrist_yaw_deg') is not None:
                self.tried.setdefault(entity.idx, set()).add(record['wrist_yaw_deg'])
            record['retry_index'] = int(failures[entity.idx])
            record['failure_stage'] = (None if record['success'] else 'planning' if 'wrist_yaw_deg' not in record
                                       else 'grasp' if record['lift_hold_steps'] < HOLD_STEPS
                                       else 'placement' if record.get('carried') else 'transport')
            if self.recovery and record.get("source_from_cache"):
                self.blind_used[entity.idx] = self.blind_used.get(entity.idx, 0) + 1
            else:
                self.blind_used[entity.idx] = 0  # 有新观测就重置盲重试预算
            attempts.append(record)  # 追加尝试记录
            if record.get("yaw_decision"): self.decision_log.append(record["yaw_decision"])
            item_label = combo_label(class_id, color_id) if self.shape_color else CLASSES[class_id].label  # 物体标签
            print(f"分类 {item_label}，物体 {entity.idx}，落点 {slot + 1}，"  # 打印分类进度
                  f"{'通过' if record['success'] else record['reason']}", flush=True)  # 打印进度
            if record["success"]:  # 成功
                completed.add(entity.idx)  # 标记完成
                if self.shape_color:  # 形状+颜色模式
                    used_slots[(class_id, color_id)] += 1  # 颜色槽计数加一
                else:  # 旧流程
                    used_slots[class_id] += 1  # 落点计数加一
            else:  # 失败
                failures[entity.idx] += 1  # 失败计数加一
                if not record["recovered"]:  # 未能恢复
                    failures[entity.idx] = MAX_ATTEMPTS_PER_OBJECT  # 排除该件，避免反复选中
                    if reason is None:  # 尚未记录原因
                        reason = "失败后无法返回观察位（已跳过该件）"  # 记录原因
                    continue  # 继续处理其余物体
        final = []  # 终场物体状态
        for index, entity in enumerate(self.env.objects):  # 遍历环境物体
            shape_id = index // self.instances_per_class  # 形状编号
            slot = (  # 实际分配到的槽位
                self.entity_slot.get(entity.idx, index % self.instances_per_class)
                if self.shape_color else None  # 旧流程不按槽
            )
            final.append({  # 记录单个物体
                "class_id": shape_id,  # 形状编号
                "color_id": slot if self.shape_color else 0,  # 深浅槽位
                "entity_id": entity.idx,  # 实体编号
                "cycle_passed": entity.idx in completed,  # 本轮是否通过
                **self.placement(entity, shape_id, slot),  # 放置判定
            })  # 追加

        slot_ok = True  # 深浅排序是否正确
        if self.shape_color:  # 形状+深浅模式
            slot_ok = all(  # 感知排序需与真实亮度排序一致
                self.entity_slot.get(entity.idx) == self.env.object_slots[index]  # 实体→槽位 vs 真值
                for index, entity in enumerate(self.env.objects)  # 遍历物体
            )
        success = (  # 整体成功判定
            len(completed) == self.total_objects  # 全部处理
            and all(row["placed"] for row in final)  # 全部在槽内
            and slot_ok  # 深浅顺序正确
        )
        if not success and reason is None:  # 未成功且无原因
            reason = (  # 记录原因
                "深浅排序与放置槽位不一致" if not slot_ok  # 排序错误
                else "终场复核发现先前放置的物体未保持在对应区域内"  # 位置漂移
            )
        return {"success": success, "reason": reason, "steps": self.steps, "attempts": attempts, "events": events,  # 返回整轮结果
                "slot_order_ok": slot_ok,  # 深浅排序是否正确
                "target_centers_visual_m": self.target_centers, "initial_positions_m": self.initial_positions,  # 记录目标中心与初始位置
                "opening_marks": opening, "final": final, "yaw_decisions": self.decision_log,  # 返回整轮结果
                # 恢复状态机的真实记账（不把「调用过」当「成功过」）
                "recovery_audit": {
                    "blind_used": {int(k): int(v) for k, v in self.blind_used.items()},
                    "reveals": self.reveal_stats,
                    "recovers": self.recover_stats,
                    "lost_entities": sorted(int(k) for k in self.lost_entities),
                    "miss_counts": {int(k): int(v) for k, v in self.miss_counts.items()},
                    "hue_probes": self.recovery_probe_log,
                }}  # 返回整轮结果


def load_predictions(checkpoint, device):  # 加载 BC-T 各类别预测
    weights = torch.load(checkpoint, map_location=device, weights_only=True)  # 加载权重
    model = bct.make_actor().to(device).eval()  # 构建并切换评估模式
    model.load_state_dict(weights["model"])  # 载入参数
    return [bct.predict_episode("BC-T", model, weights, i, device) for i in range(len(CLASSES))]  # 返回预测列表


def summarize_run(seed, result):  # 汇总单轮结果
    by_class = [sum(row["class_id"] == i and row["placed"] and row["cycle_passed"]  # 统计分类放置数
                    for row in result["final"]) for i in range(len(CLASSES))]  # 分类放置数
    return {  # 返回字典
        "seed": seed, "success": result["success"], "steps": result["steps"], "reason": result["reason"],  # 基础信息
        "placements": sum(by_class), "placements_by_class": by_class, "attempts": len(result["attempts"]),  # 放置与尝试
        "grasped_objects": len({row["entity_id"] for row in result["attempts"]  # 统计抓取物体数
                                if row.get("lift_hold_steps") == HOLD_STEPS}),  # 抓取成功数
        "opening_objects": len(result["opening_marks"]["objects"]),  # 开局物体数
        "opening_targets": len(result["opening_marks"]["targets"]),  # 开局目标数
        "opening_layout_samples": len(result["opening_marks"]["layout_samples"]),  # 开局采样数
        "layout_seed": result["opening_marks"]["layout_seed"],  # 布局种子
        "cached_attempts": sum(row["source_from_cache"] for row in result["attempts"]),  # 缓存来源尝试数
    }  # 返回汇总字典


def run(args):  # 多场景运行入口
    torch.set_num_threads(2)  # 限制线程数
    try:  # 输出目录必须是新目录，避免与新结果混淆
        args.output.mkdir(parents=True, exist_ok=False)  # 创建输出目录
    except FileExistsError:  # 目录已存在
        raise FileExistsError(  # 抛出带操作提示的错误
            f"输出目录已存在：{args.output}。请换一个不存在的新目录（重复运行请改名，例如加日期后缀）。"
        ) from None  # 不再附带原始堆栈
    if args.device == "cuda" and not torch.cuda.is_available():  # CUDA 不可用时给出 WSL 修复提示
        raise SystemExit(  # 提前退出并说明原因
            "CUDA 不可用。WSL2 下请先 export LD_LIBRARY_PATH=/usr/lib/wsl/lib 再运行；"
            "或改用 --device cpu。"
        )
    checkpoint = args.checkpoint  # 检查点路径
    if not checkpoint.exists() and checkpoint == CHECKPOINT and Path("weights/bc-t.pt").exists():  # 默认路径缺失时回退
        checkpoint = Path("weights/bc-t.pt")  # 使用随包提供的权重
    if not checkpoint.exists():  # 仍然找不到
        raise FileNotFoundError(f"找不到检查点文件：{checkpoint}；请用 --checkpoint 指定。")  # 明确报错
    print(f"检查点 {checkpoint}，SHA-256 {bct.file_hash(checkpoint)}", flush=True)  # 启动时打印权重校验值便于核对
    task = args.task  # 任务名（旧九物体或形状+颜色新场景）
    if getattr(args, "fixed_yaw", None) is not None:
        select_yaw = lambda detection, class_id: float(args.fixed_yaw)
    elif getattr(args, "yaw_policy", None):
        if args.yaw_policy == "ppo":
            if args.yaw_checkpoint is None:
                raise ValueError("HandV2 PPO video requires --yaw-checkpoint")
            from yaw_ppo import ANGLES, network
            payload = torch.load(args.yaw_checkpoint, map_location=args.yaw_device, weights_only=True)
            if tuple(payload["angles"]) != ANGLES:
                raise ValueError("yaw checkpoint angles mismatch")
            yaw_actor = network(len(ANGLES)).to(args.yaw_device)
            yaw_actor.load_state_dict(payload["actor"]); yaw_actor.eval()
            def select_yaw(detection, class_id):
                x, y = map(float, detection.position_m[:2])
                state = torch.tensor([(x-.4)*5, y*5, (float(np.hypot(x,y))-.4)*5, *[float(class_id == i) for i in range(3)]], device=args.yaw_device)
                with torch.no_grad(): idx = int(yaw_actor(state).argmax().item())
                return ANGLES[idx]
        else:
            select_yaw = None  # 保留原版偏航轮换，不能把对照组削弱为固定零角度
    else:
        select_yaw = None
    if args.video:  # 需要录像
        env, camera = make_recording_env(args.device, task=task)  # 创建带录像环境
    else:  # 不需要录像
        env = act.make_env(device=args.device, task=task)  # 创建普通环境
    try:  # 确保环境关闭
        predictions = load_predictions(checkpoint, env.device)  # 加载预测
        summary = {"seeds": args.seeds, "control_hz": 20, "target_extents_m": env.target_extents,  # 初始化汇总
                   "table_z_m": env.table_z, "device": str(env.device),  # 记录桌面高度与设备
                   "checkpoint": str(checkpoint),  # 记录实际使用的检查点
                   "checkpoint_sha256": bct.file_hash(checkpoint), "episodes": []}  # 初始化汇总
        layout_map = json.loads(args.layout_seeds.read_text(encoding="utf8")) if args.layout_seeds else {}
        summary.update(recovery=args.recovery, fixed_yaw=args.fixed_yaw,
                       yaw_policy=args.yaw_policy,
                       recovery_identity=args.recovery_identity, recovery_appearance=args.recovery_appearance,
                       yaw_sha256=bct.file_hash(args.yaw_checkpoint) if select_yaw and args.yaw_policy == "ppo" else None,
                       yaw_device=args.yaw_device if select_yaw and args.yaw_policy == "ppo" else None, sim_device=str(env.device),
                       layout_seeds=layout_map)
        for seed in args.seeds:  # 遍历场景种子
            print(f"开始场景 {seed}", flush=True)  # 打印开始
            overview = args.output / f"seed-{seed}-opening.png"  # 开局图路径
            if args.video:  # 录像模式
                video_path = args.output / f"seed-{seed}-sorting-{HEIGHT}p.mp4"  # 视频路径
                wrist_camera = getattr(env, "wrist_record_camera", None)  # 腕部视角相机
                wrist_pose_fn = (  # 每帧读取末端 TCP
                    (lambda: env.robot.get_obs()["gripper"]["tcp_pos"]) if wrist_camera is not None else None
                )
                with SortingVideo(  # 打开录像器
                    camera, video_path, args.font,  # 主相机与字体
                    wrist_camera=wrist_camera, wrist_pose_fn=wrist_pose_fn,  # 机器人视角
                ) as capture:
                    capture.preview = getattr(args, 'preview', False)
                    capture.method = ('Next · 重试 PPO' if args.recovery else 'V2 · PPO') if select_yaw else ('Next · 规则' if args.recovery else 'BC-T · 原版')
                    capture.tick, capture.yaw_label = 0, ''
                    sorter = Sorter(env, predictions, seed, capture, layout_seed=layout_map[str(seed)] if args.layout_seeds else None, yaw_selector=select_yaw, recovery=getattr(args,"recovery",False), recovery_identity=getattr(args,"recovery_identity",False), recovery_appearance=getattr(args,"recovery_appearance",False), fixed_yaw=getattr(args,"fixed_yaw",None))  # 创建分类器
                    capture.title = f"视觉识别  |  场景 {seed}"  # 设置标题
                    capture.frame(repeat=20)  # 写入识别帧
                    result = sorter.run(overview=overview)  # 运行分类
                    count = sum(row["placed"] and row["cycle_passed"] for row in result["final"])  # 统计放置数
                    capture.title = f"分类结果  |  {count}/{sorter.total_objects} 件物体稳定放置"  # 设置结果标题
                    capture.frame(repeat=40)  # 写入结果帧
                result["video"] = {"file": video_path.name, "resolution": [WIDTH, HEIGHT],  # 记录视频信息
                                   "frames": capture.frames, "fps": FPS, "policy": args.yaw_policy}  # 记录视频信息
            else:  # 非录像模式
                result = Sorter(env, predictions, seed, layout_seed=layout_map[str(seed)] if args.layout_seeds else None, yaw_selector=select_yaw, recovery=getattr(args,"recovery",False), recovery_identity=getattr(args,"recovery_identity",False), recovery_appearance=getattr(args,"recovery_appearance",False), fixed_yaw=getattr(args,"fixed_yaw",None)).run(overview=overview)  # 直接运行
            act.write_json(args.output / f"seed-{seed}.json", result)  # 保存单轮结果
            summary["episodes"].append(summarize_run(seed, result))  # 追加汇总
            act.write_json(args.output / "summary.json", summary)  # 写出汇总
            print(f"完成场景 {seed}，{summary['episodes'][-1]}", flush=True)  # 打印完成
    finally:  # 无论成败
        env.close()  # 关闭环境


def main():  # 脚本主入口
    parser = argparse.ArgumentParser(description=__doc__)  # 以模块文档作为说明
    parser.add_argument("--seeds", type=int, nargs="+", required=True)  # 场景种子
    parser.add_argument("--output", type=Path, required=True)  # 输出目录
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,  # 检查点路径
                        help="BC-T 权重路径；默认路径缺失时回退到 weights/bc-t.pt")  # 检查点说明
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")  # 计算设备
    parser.add_argument("--task", choices=("sorting_pick_place", "sorting_shape_color"),  # 任务选择
                        default="sorting_pick_place",  # 任务选择
                        help="sorting_pick_place=旧三色 6 件；sorting_shape_color=3 形状 × 3 深浅 9 件")  # 任务选择说明
    parser.add_argument("--video", action="store_true", help="录制带阶段标注的原生 1080p 视频")  # 录像开关
    parser.add_argument("--layout-seeds", type=Path, help="JSON map from task seed to a pre-accepted layout_seed")
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--recovery-identity", action="store_true",
                        help="simulation-only experiment: restore an object's known opening class after a unique spatial re-identification")
    parser.add_argument("--recovery-appearance", action="store_true",
                        help="vision-only recovery: re-identify a moved object by its opening hue/value fingerprint (mutual best match)")
    parser.add_argument("--fixed-yaw", type=float, choices=(-35.0, 0.0, 35.0),
                        help="force one fixed yaw candidate for every grasp (paired experiment)")
    parser.add_argument("--yaw-policy", choices=("bc", "ppo"), default="bc")
    parser.add_argument("--yaw-checkpoint", type=Path)
    parser.add_argument("--yaw-device", choices=("cpu", "cuda"), default="cpu")  # 只声明一次（曾重复导致 argparse 直接报错）
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT, help="录像使用的中文字体")  # 视频字体
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    global WIDTH, HEIGHT
    if args.preview:
        import scripts.record_sorting_comparison as rec
        WIDTH = rec.WIDTH = 864
        HEIGHT = rec.HEIGHT = 486
        args.video = True
    run(args)  # 解析并运行


if __name__ == "__main__":  # 作为脚本直接执行
    main()  # 运行主入口
