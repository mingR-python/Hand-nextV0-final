"""
Config for ACT (Action Chunking with Transformers) algorithm.
"""
# 模块文档字符串：ACT（Action Chunking with Transformers，动作分块 Transformer）算法的配置

from robomimic.config.base_config import BaseConfig  # 导入 robomimic 的基础配置类，用于继承


class ACTConfig(BaseConfig):  # 定义 ACT 算法配置类，继承自 BaseConfig
    ALGO_NAME = "act"  # 算法名称标识（字符串）

    def train_config(self):  # 定义训练相关配置方法
        super().train_config()  # 调用父类的 train_config，先填充默认训练配置
        self.train.hdf5_load_next_obs = False  # 关闭从 HDF5 加载 next_obs（ACT 只需当前帧）
        self.train.seq_length = 8    # 序列长度为 8；必须与 algo.horizon.action_horizon 保持一致
        self.train.frame_stack = 1   # 帧堆叠为 1；DETR 架构只用当前帧，必须与 algo.horizon.observation_horizon 保持一致

    def algo_config(self):  # 定义算法相关配置方法
        # optimizer  # 以下为优化器配置
        self.algo.optim_params.policy.optimizer_type = "adamw"  # 策略网络优化器类型设为 AdamW
        self.algo.optim_params.policy.learning_rate.initial = 1e-4  # 初始学习率设为 1e-4
        self.algo.optim_params.policy.learning_rate.decay_factor = 0.1  # 学习率衰减因子设为 0.1（每次降为 0.1 倍）
        self.algo.optim_params.policy.learning_rate.epoch_schedule = []  # 学习率调整的 epoch 计划（空列表表示默认）
        self.algo.optim_params.policy.learning_rate.scheduler_type = "multistep"  # 学习率调度器类型设为多步衰减
        self.algo.optim_params.policy.learning_rate.do_not_lock_keys()  # 解锁学习率配置的键，允许后续修改
        self.algo.optim_params.policy.do_not_lock_keys()  # 解锁策略优化参数配置的键，允许后续修改
        self.algo.optim_params.policy.regularization.L2 = 0.0  # L2 正则化权重设为 0（不使用 L2）

        # horizons  # 以下为时间窗（horizon）配置
        self.algo.horizon.observation_horizon = 1  # 观测时间窗设为 1（只看当前帧）
        self.algo.horizon.action_horizon = 8  # 动作时间窗设为 8（一次预测 8 步动作，即分块大小）

        # CVAE encoder  # 以下为条件变分自编码器（CVAE）编码器配置
        self.algo.cvae.enabled = True       # 启用 CVAE；设为 False 则在训练与测试时都令 z=0（无 KL 损失）
        self.algo.cvae.latent_dim = 32  # 潜变量维度设为 32
        self.algo.cvae.kl_weight = 10.0   # KL 散度损失权重设为 10.0（来自 ACT 论文）
        self.algo.cvae.num_encoder_layers = 4  # CVAE 编码器层数设为 4
        self.algo.cvae.kl_warmup_epochs = 0  # KL 权重线性升温的 epoch 数（0 表示不升温）
        self.algo.cvae.kl_cycle_epochs = 0   # KL 权重循环退火的周期（0 表示不循环）

        # image backbone  # 以下为图像骨干网络配置
        self.algo.backbone.pretrained = True   # 骨干网络使用预训练权重；必须与原始 ACT 一致（backbone.py:94）
        self.algo.backbone.lr_multiplier = 0.1  # 骨干网络学习率乘数（骨干 LR = 主 LR * 此值；原始 ACT 为 1e-5 / 1e-4）
        self.algo.backbone.dilation = False    # 关闭膨胀卷积（False 时不把 layer4 步长替换为膨胀 → 得到 7×7 token）

        # image augmentation (applied directly in backbone path, bypasses obs encoder)  # 图像增强配置（直接在骨干路径中应用，绕过观测编码器）
        self.algo.augmentation.crop_height = 0      # 裁剪高度（像素）；0 表示不裁剪（用完整图像）
        self.algo.augmentation.crop_width = 0       # 裁剪宽度（像素）；0 表示不裁剪
        self.algo.augmentation.color_jitter = False  # 训练时是否随机颜色抖动（False 表示关闭）

        # temporal ensembling  # 以下为时序集成（temporal ensembling）配置
        self.algo.temporal_ensemble.enabled = True        # 启用时序集成；False 表示直接执行最新分块的首个动作、不做融合
        self.algo.temporal_ensemble.k = 0.01              # 指数衰减率
        self.algo.temporal_ensemble.recency_bias = False  # False 为论文默认（最旧分块权重最高）；True 表示最新分块权重最高

        # transformer decoder  # 以下为 Transformer 解码器配置
        self.algo.transformer.embed_dim = 512  # 词嵌入维度设为 512
        self.algo.transformer.num_layers = 6  # Transformer 层数设为 6
        self.algo.transformer.num_heads = 8  # 多头注意力头数设为 8
        self.algo.transformer.feedforward_dim = 2048  # 前馈网络隐藏层维度设为 2048
        self.algo.transformer.emb_dropout = 0.1  # 词嵌入层 dropout 概率设为 0.1
        self.algo.transformer.attn_dropout = 0.1  # 注意力层 dropout 概率设为 0.1
        self.algo.transformer.block_output_dropout = 0.1  # 块输出 dropout 概率设为 0.1
        self.algo.transformer.sinusoidal_embedding = False  # 是否使用正弦位置编码（False 表示不使用）
        self.algo.transformer.activation = "gelu"  # 激活函数设为 GELU
        self.algo.transformer.nn_parameter_for_timesteps = True  # 时间步使用可学习参数（True）
