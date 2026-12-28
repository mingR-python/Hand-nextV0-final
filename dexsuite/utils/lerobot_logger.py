"""Write DexSuite rollouts to LeRobot datasets.

Frames are flattened into LeRobot feature dictionaries and image observations are kept as uint8 arrays. Dataset metadata mirrors the environment options and action layout so recorded runs can be interpreted offline.
"""

import json  # JSON 读写
from datetime import datetime, timezone  # 生成 UTC 时间戳
from pathlib import Path  # 路径操作

import gymnasium as gym  # 用于识别 Gym 空间类型
import numpy as np  # 数值数组计算
import torch  # 张量判断与转换
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # LeRobot 数据集类

try:  # 兼容不同 LeRobot 版本中 write_info 的位置
    from lerobot.datasets.io_utils import write_info  # 旧版路径
except ModuleNotFoundError:  # LeRobot >= 0.4（新版把 write_info 移到 utils）
    from lerobot.datasets.utils import write_info  # 新版路径

from dexsuite.utils.options_utils import get_ds_converter  # 获取选项序列化转换器

DEFAULT_DATASET_ROOT = Path("collected_dataset")  # 默认数据集根目录


class _ScalarCompatibleDataset(LeRobotDataset):  # 兼容标量列的 LeRobot 数据集子类
    """Preserve LeRobot features while giving Arrow genuine scalar columns.

    LeRobot 0.4.4 stacks shape-(1,) numeric features to (T,1), but its
    HuggingFace feature is Value, not a sequence. NumPy 2.4 correctly rejects
    float(array([x])). Normalize only those scalar columns at the Arrow boundary;
    statistics and add_frame validation retain the original feature shapes.
    """
    def _save_episode_data(self, episode_buffer):  # 覆写保存剧集数据的方法
        import datasets  # HuggingFace datasets 库，用于识别 Value 类型
        compatible = dict(episode_buffer)  # 复制缓冲，避免修改原对象
        for key, feature in self.hf_features.items():  # 遍历所有 HF 特征
            if isinstance(feature, datasets.Value):  # 仅处理标量特征
                value = np.asarray(compatible[key])  # 取值转为数组
                if value.ndim == 2 and value.shape[1] == 1:  # (T,1) 形状需压平
                    compatible[key] = value[:, 0]  # 压成 (T,)
        return super()._save_episode_data(compatible)  # 调用父类保存


class LeRobotLogger:  # 将环境推演记录为磁盘上的 LeRobot 数据集
    """Record environment rollouts into a LeRobotDataset on disk."""

    @staticmethod  # 静态方法
    def _arm_repo_part(arm_options) -> str:  # 由机械臂选项拼出仓库名字段
        part = str(arm_options.manipulator)  # 机械臂名称
        if arm_options.gripper is not None:  # 若配置了夹爪
            part = f"{part}_{arm_options.gripper}"  # 拼接夹爪名
        return part  # 返回组合字段

    def __init__(self, task, env, root_dir=None, dataset_dir=None, extra_features=None):  # 构造记录器
        """Initialize the object.

        Args:
        task: Task name used in the dataset repo ID and output folder structure.
        env: DexSuite environment instance that provides spaces and options metadata.
        root_dir: Root directory to store datasets under. Defaults to None.
        dataset_dir: Exact dataset directory that overrides the timestamp layout. Defaults to None.
        """
        self.env = env  # 保存环境引用
        self.schema = self.extract_scheme(  # 由观测/动作空间生成特征模式
            self.env.observation_space,  # 观测空间
            self.env.action_space,  # 动作空间
            parent_key="obs",  # 观测键前缀
            rgb_as="video",  # RGB 以视频编码
        )  # 模式构建完成

        self.extra_features = dict(extra_features or {})  # 复制额外特征
        overlap = self.schema.keys() & self.extra_features.keys()  # 检查键冲突
        if overlap:  # 存在冲突键
            raise ValueError(f"Extra features overwrite native fields: {sorted(overlap)}")  # 报错
        self.schema.update(self.extra_features)  # 合并额外特征
        self.sim = self.env.sim_options  # 仿真选项
        self.robot_options = self.env.robot_options  # 机器人选项
        self.cameras_options = self.env.cameras_options  # 相机选项
        self.task = task  # 任务名
        self.fps = int(self.sim.control_hz)  # 采样帧率
        self.repo_id = ""  # 仓库 id 初值

        if self.robot_options.type_of_robot == "single":  # 单臂配置
            arm = self._arm_repo_part(self.robot_options.single)  # 机械臂字段
            self.repo_id = f"lerobot/dexsuite_{self.task}_{arm}"  # 组装仓库 id
        elif self.robot_options.type_of_robot == "bimanual":  # 双臂配置
            left = self._arm_repo_part(self.robot_options.left)  # 左臂字段
            right = self._arm_repo_part(self.robot_options.right)  # 右臂字段
            self.repo_id = f"lerobot/dexsuite_{self.task}_left_{left}_right_{right}"  # 组装双臂仓库 id

        timestamp = datetime.now(timezone.utc).strftime("%y%m%d_%H%M%S")  # 生成 UTC 时间戳
        if dataset_dir is not None:  # 显式指定目录优先
            self.dataset_dir = Path(dataset_dir)  # 使用指定目录
        elif root_dir is None:  # 未指定根目录
            self.dataset_dir = (  # 采用默认根目录布局
                DEFAULT_DATASET_ROOT / self.task / f"{self.task}_{timestamp}"  # 任务目录下带时间戳
            )  # 目录拼接结束
        else:  # 指定了根目录
            self.dataset_dir = Path(root_dir) / self.task / f"{self.task}_{timestamp}"  # 根目录下任务目录带时间戳
        info_path = self.dataset_dir / "meta" / "info.json"  # 元信息文件路径
        if info_path.exists():  # 数据集已存在
            saved = json.loads(info_path.read_text())  # 读取旧元信息
            features = saved["features"]  # 旧特征定义
            mismatched = [key for key, spec in self.schema.items()  # 找出不匹配的字段
                          if key not in features or features[key]["dtype"] != spec["dtype"]  # 缺失或类型不同
                          or tuple(features[key]["shape"]) != tuple(spec["shape"])]  # 或形状不同
            if saved["fps"] != self.fps or mismatched:  # 帧率或字段不一致
                raise ValueError(f"Existing LeRobot dataset schema/fps differs; use a new directory. Fields: {mismatched}")  # 报错
            self.ds = _ScalarCompatibleDataset(  # 加载已有数据集
                repo_id=self.repo_id,  # 仓库 id
                root=self.dataset_dir,  # 数据集根目录
                download_videos=True,  # 允许下载视频
            )  # 加载完成
        else:  # 数据集不存在
            self.ds = _ScalarCompatibleDataset.create(  # 新建数据集
                repo_id=self.repo_id,  # 仓库 id
                root=self.dataset_dir,  # 数据集根目录
                fps=self.fps,  # 帧率
                features=self.schema,  # 特征模式
                use_videos=True,  # 使用视频编码
            )  # 创建完成
        self._metadata()  # 写入元数据文件

    def add_step_pre(self, obs_before, action, reward, terminated, truncated, info, extra_frame=None):  # 添加一步转移
        """Add one transition to the current episode buffer.

        Args:
            obs_before: Observation dictionary before the action is applied.
            action: Action tensor to validate or dispatch.
            reward: Reward value for the transition.
            terminated: Termination flag for the transition.
            truncated: Truncation flag for the transition.
            info: Environment info dictionary for the transition.
        """
        frame = self._construct_frame(  # 把单步展开成帧字典
            obs_before,  # 动作前观测
            reward,  # 奖励
            terminated,  # 终止标志
            truncated,  # 截断标志
            info,  # 附加信息
            action,  # 动作
        )  # 帧构建完成
        extra_frame = dict(extra_frame or {})  # 复制额外帧数据
        if extra_frame.keys() != self.extra_features.keys():  # 键必须与声明一致
            raise ValueError("Extra frame keys must match declared extra features")  # 不一致则报错
        frame.update(extra_frame)  # 合并额外帧
        # Double-precision physics may return float64 observations while the
        # environment's public observation space still declares float32.
        for key, feature in self.schema.items():  # 遍历特征模式
            if feature["dtype"].startswith("float") and key in frame:  # 仅处理存在的浮点特征
                value = np.asarray(frame[key])  # 取值转为数组
                if np.issubdtype(value.dtype, np.floating):  # 仅处理浮点数据
                    value = value.astype(feature["dtype"], copy=False)  # 转换为声明的精度
                    if not np.isfinite(value).all():  # 检查是否存在非有限值
                        raise ValueError(f"Nonfinite feature after schema conversion: {key}")  # 有则报错
                    frame[key] = value  # 写回转换后的值
        self.ds.add_frame(frame)  # 加入数据集帧缓冲

    def save_episode(self):  # 保存当前剧集
        """Finalize and save the current episode to the dataset."""
        self.ds.save_episode()  # 调用数据集保存

    def clear_buffer(self):  # 丢弃当前剧集缓冲
        # lerobot clear_episode_buffer() only deletes buffered frames for
        # meta.image_keys; VIDEO keys buffered pngs survive and get encoded
        # into the NEXT saved episode video (dropped attempts leaked into
        # episode 0 on 2026-09-03). Delete them ourselves.
        import shutil  # 目录删除工具
        self.ds._wait_image_writer()  # 等待图片写入线程完成
        ep = self.ds.episode_buffer["episode_index"]  # 当前剧集索引
        ep = int(ep if not hasattr(ep, "__len__") else ep[0])  # 兼容标量与数组两种形式
        for key in self.ds.meta.video_keys:  # 遍历视频键
            img_dir = self.ds._get_image_file_dir(ep, key)  # 该键对应的临时图片目录
            if img_dir.is_dir():  # 目录存在时
                shutil.rmtree(img_dir, ignore_errors=True)  # 递归删除
        """Clear the current episode buffer without saving."""
        self.ds.clear_episode_buffer()  # 调用数据集清空缓冲

    def close(self):  # 关闭记录器
        """Close the logger and flush dataset state."""
        if self.ds.episode_buffer and self.ds.episode_buffer.get("size", 0):  # 缓冲非空
            self.clear_buffer()  # 先清空未保存的缓冲
        self.ds.finalize()  # 完成数据集写入

    def extract_scheme(  # 由观测空间构建特征模式
        self,  # 实例自身
        obs_space: gym.spaces.Dict,  # 观测空间（Dict）
        action_space: gym.spaces.Space | None = None,  # 可选动作空间
        *,  # 其后参数只能按关键字传入
        parent_key: str = "obs",  # 观测键前缀
        add_action_feature: bool = False,  # 弃用参数
        action_key: str = "obs.state.other.action",  # 弃用参数
        rgb_as: str = "video",  # RGB 编码方式
    ) -> dict[str, dict]:  # 返回特征字典
        """Build the LeRobot feature schema from an observation space.

        Args:
            obs_space: Gymnasium Dict observation space.
            action_space: Optional action space (used to populate the "action" feature).
            parent_key: Prefix for nested observation keys.
            add_action_feature: Deprecated (kept for API compatibility).
            action_key: Deprecated (kept for API compatibility).
            rgb_as: How to encode RGB observations (currently always uses "video").

        Returns:
            dict[str, dict]: Mapping of flattened feature names to dtype/shape metadata.
        """
        del add_action_feature, action_key  # 弃用参数直接丢弃
        schema: dict[str, dict] = {}  # 特征模式容器
        for key, val in obs_space.items():  # 遍历观测空间子项
            new_key = f"{parent_key}.{key}" if parent_key else key  # 拼接完整键名
            if isinstance(val, gym.spaces.Dict):  # 嵌套 Dict 递归展开
                schema.update(  # 合并子模式
                    self.extract_scheme(  # 递归调用
                        val,  # 子空间
                        action_space,  # 动作空间
                        parent_key=new_key,  # 传递新前缀
                        rgb_as=rgb_as,  # 传递 RGB 方式
                    ),  # 递归调用结束
                )  # 合并结束
            elif isinstance(val, gym.spaces.Box):  # Box 数值空间
                shape = val.shape if val.shape != () else (1,)  # 标量视作长度 1
                if new_key.startswith("obs.cameras.") and new_key.endswith(".rgb"):  # 相机 RGB 观测
                    schema[new_key] = {"dtype": "video", "shape": shape}  # 记为视频特征
                else:  # 普通数值观测
                    schema[new_key] = {"dtype": str(val.dtype), "shape": shape}  # 记录类型与形状
        schema.update(  # 追加固定字段
            {  # 固定字段字典
                "reward": {"dtype": "float32", "shape": (1,)},  # 奖励
                "truncated": {"dtype": "bool", "shape": (1,)},  # 截断标志
                "terminated": {"dtype": "bool", "shape": (1,)},  # 终止标志
                "success": {"dtype": "bool", "shape": (1,)},  # 成功标志
                "failure": {"dtype": "bool", "shape": (1,)},  # 失败标志
            },  # 固定字段字典结束
        )  # 固定字段结束
        act_shape = action_space.shape  # 动作维度
        schema["action"] = {"dtype": "float32", "shape": act_shape}  # 动作特征
        return schema  # 返回完整模式

    def _construct_frame(  # 把单步展开为 LeRobot 帧字典
        self,  # 实例自身
        obs,  # 观测
        reward,  # 奖励
        terminated,  # 终止标志
        truncated,  # 截断标志
        info,  # 信息
        action,  # 动作
    ):  # 无返回类型注解
        """Flatten a step into the LeRobot frame dict expected by LeRobotDataset."""
        frame = {}  # 帧字典

        def flatten(o, prefix="obs"):  # 递归展平嵌套观测
            for k, v in o.items():  # 遍历键值
                nk = f"{prefix}.{k}" if prefix else k  # 拼接完整键名
                if isinstance(v, dict):  # 子字典继续递归
                    flatten(v, nk)  # 递归展开
                else:  # 叶子值
                    frame[nk] = (  # 写入帧
                        v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v  # 张量脱离计算图转 numpy
                    )  # 写入结束

        flatten(obs)  # 展平观测

        def to_np1(x, dtype):  # 转为至少一维数组并指定类型
            if isinstance(x, torch.Tensor):  # 张量先转 numpy
                x = x.detach().cpu().numpy()  # 脱离计算图并转 CPU
            x = np.asarray(x)  # 统一转数组
            if x.shape == ():  # 标量补一维
                x = x.reshape(  # 形变
                    1,  # 长度为 1
                )  # 形变结束
            return x.astype(dtype, copy=False)  # 转换类型并返回

        frame["reward"] = to_np1(reward, np.float32)  # 奖励
        frame["success"] = to_np1(info.get("success", False), np.bool_)  # 成功标志
        frame["failure"] = to_np1(info.get("failure", False), np.bool_)  # 失败标志
        frame["truncated"] = to_np1(truncated, np.bool_)  # 截断标志
        frame["terminated"] = to_np1(terminated, np.bool_)  # 终止标志
        frame["action"] = to_np1(action, np.float32)  # 动作
        frame["task"] = self.task  # 任务名
        return frame  # 返回帧字典

    def _metadata(self):  # 写入数据集元数据
        """Write dataset metadata files (options + action layout)."""
        info = self.ds.meta.info  # 取元信息字典
        self._save_layout_json()  # 写动作布局
        info["task"] = self.task  # 记录任务名
        info["options"] = self._save_options_json()  # 记录环境选项
        write_info(info, self.ds.meta.root)  # 持久化元信息

    def _save_layout_json(self):  # 持久化动作布局
        """Persist the action layout (segment breakdown) to meta/action_layout.json."""
        layout = self.env.robot._layout  # 取机器人动作布局
        meta_dir = self.dataset_dir / "meta"  # 元数据目录
        meta_dir.mkdir(parents=True, exist_ok=True)  # 确保目录存在
        payload = {  # 待写入内容
            "total_dim": layout.total_dim,  # 动作总维度
            "segments": [  # 各动作段列表
                {  # 单个动作段字典
                    "name": ".".join(seg.name),  # 段名
                    "start": int(seg.start),  # 起始索引
                    "stop": int(seg.stop),  # 结束索引
                    "width": int(seg.width()),  # 宽度
                    "ctrl_type": type(seg.ctrl).__name__,  # 控制器类型名
                }  # 单个动作段字典结束
                for seg in layout.segments  # 遍历各段
            ],  # 段列表结束
        }  # payload 结束
        with (meta_dir / "action_layout.json").open("w") as f:  # 打开文件写入
            json.dump(payload, f, indent=2)  # 缩进 2 序列化

    def _save_options_json(self):  # 持久化环境选项
        """Persist the environment options to meta/env_config.json."""
        meta_dir = self.dataset_dir / "meta"  # 元数据目录
        meta_dir.mkdir(parents=True, exist_ok=True)  # 确保目录存在
        c = get_ds_converter()  # 取序列化转换器
        blob = {}  # 待写入内容
        blob["task"] = self.task  # 任务名
        blob["options"] = {  # 选项集合
            "sim": c.unstructure(self.sim),  # 仿真选项
            "robot": c.unstructure(self.robot_options),  # 机器人选项
            "cameras": c.unstructure(self.cameras_options),  # 相机选项
        }  # 选项集合结束
        # Freeze resolved mount/intrinsic settings: old datasets must not depend
        # on a future version of cameras.yaml during conversion or evaluation.
        if hasattr(self.env, "camera_sys"):  # 环境含相机系统
            dynamic = blob["options"]["cameras"]["dynamic"]  # 动态相机配置
            for name, (_, spec, _, _) in self.env.camera_sys._dyn_specs.items():  # 遍历已解析的动态相机
                dynamic[name] = c.unstructure(spec)  # 冻结其规格
        with (meta_dir / "env_config.json").open("w") as f:  # 打开文件写入
            json.dump(blob, f, indent=2)  # 缩进 2 序列化
