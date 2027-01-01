"""Share robomimic-specific DexSuite imitation-learning helpers."""  # 模块文档字符串：共享 robomimic 相关的 DexSuite 模仿学习辅助函数

from .config_store import (  # 从 config_store 模块导入配置/预设相关函数
    apply_preset_config,  # 应用预设配置
    list_policy_presets,  # 列出策略预设
    list_rollout_presets,  # 列出 rollout 预设
    load_dataset_registry,  # 加载数据集注册表
    load_policy_preset,  # 加载策略预设
    load_rollout_preset,  # 加载 rollout 预设
    policy_algo_name,  # 获取策略算法名
    policy_no_images,  # 判断策略是否无图像
    policy_obs_profile,  # 获取策略观测画像
    preset_summary,  # 生成预设摘要
    rollout_arg_defaults,  # 获取 rollout 参数默认值
)  # 结束 config_store 导入
from .obs_profiles import (  # 从 obs_profiles 模块导入观测画像相关符号
    ObservationProfile,  # 观测画像类
    default_camera_names,  # 默认相机名
    hdf5_has_visual_observations,  # 判断 HDF5 是否含视觉观测
    infer_observation_profile,  # 推断观测画像
    resolve_observation_yaml,  # 解析观测 YAML 配置
    task_low_dim_keys,  # 任务的低维观测键
    write_observation_profile_yaml,  # 写出观测画像 YAML
)  # 结束 obs_profiles 导入
from .rollout_env import (  # 从 rollout_env 模块导入 rollout 环境相关函数
    ensure_dexsuite_rollout_patches,  # 确保 DexSuite rollout 补丁已应用
    obs_keys_from_config,  # 从配置中取观测键
)  # 结束 rollout_env 导入

__all__ = [  # 声明对外公开的接口列表
    "ObservationProfile",  # 观测画像类
    "apply_preset_config",  # 应用预设配置
    "default_camera_names",  # 默认相机名
    "ensure_dexsuite_rollout_patches",  # 确保 rollout 补丁
    "hdf5_has_visual_observations",  # HDF5 是否含视觉观测
    "infer_observation_profile",  # 推断观测画像
    "list_policy_presets",  # 列出策略预设
    "list_rollout_presets",  # 列出 rollout 预设
    "load_dataset_registry",  # 加载数据集注册表
    "load_policy_preset",  # 加载策略预设
    "load_rollout_preset",  # 加载 rollout 预设
    "obs_keys_from_config",  # 从配置取观测键
    "policy_algo_name",  # 策略算法名
    "policy_no_images",  # 策略是否无图像
    "policy_obs_profile",  # 策略观测画像
    "preset_summary",  # 预设摘要
    "resolve_observation_yaml",  # 解析观测 YAML
    "rollout_arg_defaults",  # rollout 参数默认值
    "task_low_dim_keys",  # 任务低维观测键
    "write_observation_profile_yaml",  # 写出观测画像 YAML
]  # 结束 __all__ 列表
