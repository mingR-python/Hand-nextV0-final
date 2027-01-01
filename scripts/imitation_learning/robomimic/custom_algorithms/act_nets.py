"""
Network architecture for ACT (Action Chunking with Transformers).

Reference: "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware"
           Zhao et al., RSS 2023  --  https://github.com/tonyzhaozh/act

The policy predicts a chunk of future actions in one forward pass rather than a single
action. A CVAE encoder compresses the ground-truth action chunk into a latent z during
training; at test time z=0 and only the transformer decoder runs.

Adapted from the original ACT code (detr/models/detr_vae.py), Copyright (c) 2023
Tony Z. Zhao, MIT License (LICENSE-ACT in this folder), and from DETR
(https://github.com/facebookresearch/detr, models/transformer.py,
models/position_encoding.py and models/backbone.py), Copyright (c) Facebook, Inc. and
its affiliates, Apache License 2.0 (LICENSE-DETR in this folder). Modified by the
DexSuite authors, NOTICE in this folder lists the changes.

Kept in its own module rather than in policy_nets.py so that adding ACT to a robomimic
checkout touches no existing file beyond two __init__ registrations.
"""
import math  # 数学常数（pi）与幂运算
from collections import OrderedDict  # 有序字典，保持观测键顺序

import numpy as np  # 数值计算（位置编码表构建）

import torch  # PyTorch 张量
import torch.nn as nn  # PyTorch 神经网络模块
import torch.nn.functional as F  # 函数式接口（激活函数）

import robomimic.utils.tensor_utils as TensorUtils  # robomimic 张量工具
from robomimic.models.base_nets import Module  # robomimic 网络基类
from robomimic.models.obs_nets import ObservationGroupEncoder  # 观测分组编码器


def reparametrize(mu, logvar):  # 重参数化采样：z = mu + std * eps
    std = logvar.div(2).exp()  # 由对数方差得到标准差
    eps = torch.randn_like(std)  # 采样标准正态噪声
    return mu + std * eps  # 返回采样得到的隐变量


def get_sinusoid_encoding_table(n_position, d_hid):  # 构造正弦位置编码表
    """
    Sinusoidal position encoding table.
    Ported from the original ACT codebase (detr_vae.py).
    Returns a fixed (non-trainable) table of shape [1, n_position, d_hid].
    """
    def get_position_angle_vec(position):  # 计算某一位置各维度的角度
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]  # 按维度频率缩放位置

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])  # 计算所有位置的角度表
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # even dims: sin  # 偶数维度取正弦
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # odd dims: cos  # 奇数维度取余弦
    return torch.FloatTensor(sinusoid_table).unsqueeze(0)  # [1, n_position, d_hid]  # 转为张量并补 batch 维


_DETR_ACTIVATIONS = {"relu": F.relu, "gelu": F.gelu, "glu": F.glu}  # 可用激活函数映射


class _DetrEncoderLayer(nn.Module):  # DETR 风格编码器层
    """
    Transformer encoder layer that re-injects positional encodings into Q and K
    at every forward pass, matching the original DETR/ACT implementation
    (transformer.py TransformerEncoderLayer.forward_post lines 171-178).

    Positional info is added to Q and K but NOT to V. This keeps the spatial
    signal fresh at every attention layer rather than letting it dilute through
    residual connections from layer 0 only.
    """
    def __init__(self, d_model, nhead, dim_feedforward, dropout, activation):  # 初始化编码器层
        super().__init__()  # 调用父类初始化
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)  # 多头自注意力
        self.linear1 = nn.Linear(d_model, dim_feedforward)  # 前馈第一层
        self.linear2 = nn.Linear(dim_feedforward, d_model)  # 前馈第二层
        self.norm1 = nn.LayerNorm(d_model)  # 自注意力后的层归一化
        self.norm2 = nn.LayerNorm(d_model)  # 前馈后的层归一化
        self.dropout = nn.Dropout(dropout)  # 前馈内部 dropout
        self.dropout1 = nn.Dropout(dropout)  # 自注意力残差 dropout
        self.dropout2 = nn.Dropout(dropout)  # 前馈残差 dropout
        self.act = _DETR_ACTIVATIONS[activation]  # 选择激活函数

    def forward(self, src, pos=None):  # 前向计算
        # pos added to Q and K, not V — matches transformer.py lines 171-172  # 位置编码加到 Q 和 K，不加到 V
        q = k = src if pos is None else src + pos  # Q 与 K 使用带位置编码的输入
        src2 = self.self_attn(q, k, value=src)[0]  # 执行自注意力，V 用原始输入
        src = src + self.dropout1(src2)  # 残差连接
        src = self.norm1(src)  # 归一化
        src2 = self.linear2(self.dropout(self.act(self.linear1(src))))  # 前馈网络
        src = src + self.dropout2(src2)  # 残差连接
        src = self.norm2(src)  # 归一化
        return src  # 返回输出


class _DetrDecoderLayer(nn.Module):  # DETR 风格解码器层
    """
    Transformer decoder layer that re-injects positional encodings at every
    forward pass, matching the original DETR/ACT implementation
    (transformer.py TransformerDecoderLayer.forward_post lines 229-250).

    Self-attention:  query_pos added to Q and K, not V.
    Cross-attention: query_pos added to Q, pos (encoder spatial pos) added to K, not V.
    """
    def __init__(self, d_model, nhead, dim_feedforward, dropout, activation):  # 初始化解码器层
        super().__init__()  # 调用父类初始化
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)  # 自注意力
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)  # 交叉注意力
        self.linear1 = nn.Linear(d_model, dim_feedforward)  # 前馈第一层
        self.linear2 = nn.Linear(dim_feedforward, d_model)  # 前馈第二层
        self.norm1 = nn.LayerNorm(d_model)  # 自注意力后归一化
        self.norm2 = nn.LayerNorm(d_model)  # 交叉注意力后归一化
        self.norm3 = nn.LayerNorm(d_model)  # 前馈后归一化
        self.dropout = nn.Dropout(dropout)  # 前馈内部 dropout
        self.dropout1 = nn.Dropout(dropout)  # 自注意力残差 dropout
        self.dropout2 = nn.Dropout(dropout)  # 交叉注意力残差 dropout
        self.dropout3 = nn.Dropout(dropout)  # 前馈残差 dropout
        self.act = _DETR_ACTIVATIONS[activation]  # 激活函数

    def forward(self, tgt, memory, pos=None, query_pos=None):  # 前向计算
        # Self-attention: query_pos to Q and K, not V — transformer.py lines 236-237  # 自注意力：query_pos 加到 Q/K
        q = k = tgt if query_pos is None else tgt + query_pos  # Q 与 K 带查询位置编码
        tgt2 = self.self_attn(q, k, value=tgt)[0]  # 自注意力，V 用原始目标
        tgt = tgt + self.dropout1(tgt2)  # 残差连接
        tgt = self.norm1(tgt)  # 归一化
        # Cross-attention: query_pos to Q, encoder pos to K of memory, not V  # 交叉注意力：query_pos 加到 Q，pos 加到 K
        # — transformer.py lines 241-244  # 对应原始实现
        tgt2 = self.cross_attn(  # 交叉注意力
            query=tgt if query_pos is None else tgt + query_pos,  # 查询带 query_pos
            key=memory if pos is None else memory + pos,  # 键带编码器位置
            value=memory,  # 值用原始记忆
        )[0]
        tgt = tgt + self.dropout2(tgt2)  # 残差连接
        tgt = self.norm2(tgt)  # 归一化
        # FFN  # 前馈网络
        tgt2 = self.linear2(self.dropout(self.act(self.linear1(tgt))))  # 前馈变换
        tgt = tgt + self.dropout3(tgt2)  # 残差连接
        tgt = self.norm3(tgt)  # 归一化
        return tgt  # 返回输出


class PositionEmbeddingSine(nn.Module):  # 二维正弦位置编码
    """
    2D sinusoidal position encoding for image feature maps.
    Ported from the original DETR / ACT codebase (position_encoding.py).

    Each spatial position (row, col) in the feature map gets a unique encoding
    vector. Half the dimensions encode the y-position (row), the other half
    encode the x-position (column), using sin/cos at different frequencies —
    the same idea as 1D sinusoidal embeddings in "Attention Is All You Need",
    but extended to 2D so the transformer knows where each image patch came from.

    Args:
        num_pos_feats: half of the output dimension (output is num_pos_feats*2,
                       since half is used for x and half for y)
        temperature: controls the frequency range of the sinusoids
        normalize: if True, normalize positions to [0, 2*pi] range
        scale: normalization scale (defaults to 2*pi if normalize=True)
    """
    def __init__(self, num_pos_feats=128, temperature=10000, normalize=True, scale=None):  # 初始化位置编码
        super().__init__()  # 调用父类初始化
        self.num_pos_feats = num_pos_feats  # 半输出维度
        self.temperature = temperature  # 频率温度
        self.normalize = normalize  # 是否归一化
        if scale is None and normalize:  # 若未指定缩放且需归一化
            scale = 2 * math.pi  # 默认缩放到 2π
        self.scale = scale  # 缩放系数

    def forward(self, x):  # 前向计算
        """
        Args:
            x: image feature tensor of shape [B, C, H, W]
        Returns:
            pos: position encoding of shape [1, num_pos_feats*2, H, W]
                 (batch dim is 1 because positions are the same for all images)
        """
        # Create cumulative position indices for rows (y) and columns (x)  # 生成行/列的累计位置索引
        # not_mask is all ones — in original DETR this would mask padded regions,  # 全 1 掩码（ACT 无 padding）
        # but ACT doesn't use padding masks, so every position is valid  # 因此每个位置都有效
        not_mask = torch.ones(1, x.shape[2], x.shape[3], device=x.device, dtype=torch.float32)  # 全 1 掩码
        y_embed = not_mask.cumsum(1)  # [1, H, W] — row indices: 1, 2, ..., H  # 行累计索引
        x_embed = not_mask.cumsum(2)  # [1, H, W] — col indices: 1, 2, ..., W  # 列累计索引

        # Normalize to [0, 2*pi] range so positions are scale-invariant  # 归一化到 [0,2π]，使位置与尺度无关
        if self.normalize:  # 若需归一化
            eps = 1e-6  # 防止除零的小量
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale  # 行归一化
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale  # 列归一化

        # Create frequency bands: temperature^(2i/D) for i = 0, 1, ..., D/2-1  # 构造频率带
        # Lower dimensions = lower frequency (coarse position), higher = finer  # 低维低频、高维高频
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)  # 维度索引
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)  # 计算各维频率

        # Divide positions by frequency bands → [1, H, W, num_pos_feats]  # 位置除以频率
        pos_x = x_embed[:, :, :, None] / dim_t  # x 方向编码
        pos_y = y_embed[:, :, :, None] / dim_t  # y 方向编码

        # Interleave sin and cos: even dims get sin, odd dims get cos  # 偶维取 sin、奇维取 cos 交替
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)  # x 编码拼接
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)  # y 编码拼接

        # Concatenate y and x encodings → [1, H, W, num_pos_feats*2]  # 拼接 y 与 x 编码
        # Then permute to channel-first: [1, num_pos_feats*2, H, W]  # 转置为通道优先
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)  # 拼接并转置
        return pos  # 返回位置编码


class ActionChunkingTransformerActorNetwork(Module):  # ACT 策略网络
    """
    DETR-style ACT policy: a bidirectional encoder processes observation tokens
    (images as spatial tokens + proprioception + latent z), and a decoder with
    cross-attention predicts action chunks from learned query embeddings.
    A CVAE encoder compresses the action sequence into a latent variable z during
    training; at test time z=0 is used.
    """

    def __init__(  # 初始化 ACT 网络
        self,  # 实例
        obs_shapes,  # 观测形状字典
        ac_dim,  # 动作维度
        observation_horizon,  # 观测视野
        action_horizon,  # 动作视野
        transformer_embed_dim,  # Transformer 嵌入维度
        transformer_num_layers,  # 解码器层数
        transformer_num_heads,  # 注意力头数
        transformer_feedforward_dim=2048,  # 前馈维度
        transformer_emb_dropout=0.1,  # 嵌入 dropout
        transformer_attn_dropout=0.1,  # 注意力 dropout
        transformer_block_output_dropout=0.1,  # 块输出 dropout
        transformer_sinusoidal_embedding=False,  # 是否正弦嵌入
        transformer_activation="gelu",  # 激活函数
        transformer_nn_parameter_for_timesteps=False,  # 时间步是否用可学习参数
        goal_shapes=None,  # 目标观测形状
        encoder_kwargs=None,  # 观测编码器参数
        latent_dim=32,  # 隐变量维度
        cvae_num_encoder_layers=4,  # CVAE 编码器层数
        cvae_num_heads=8,  # CVAE 注意力头数
        cvae_feedforward_dim=2048,  # CVAE 前馈维度
        cvae_dropout=0.1,  # CVAE dropout
        # DETR-specific parameters (with defaults so act.py needs no changes)  # DETR 专用参数
        detr_encoder_num_layers=4,  # DETR 编码器层数
        detr_feedforward_dim=2048,  # DETR 前馈维度
        backbone_pretrained=True,  # 骨干是否预训练
        backbone_dilation=False,  # 骨干是否使用空洞卷积
        # Image augmentation applied directly in backbone path (bypasses obs encoder)  # 图像增强（绕过观测编码器）
        img_aug_crop_height=0,   # 0 = no crop; front camera gets random crop, wrist gets center crop  # 裁剪高度
        img_aug_crop_width=0,  # 裁剪宽度
        img_aug_color_jitter=False,  # 是否颜色抖动
    ):
        super().__init__()  # 调用父类初始化

        assert isinstance(obs_shapes, OrderedDict)  # 观测形状必须是有序字典
        assert observation_horizon >= 1  # 观测视野至少 1
        assert action_horizon >= 1  # 动作视野至少 1

        self.obs_shapes = OrderedDict(obs_shapes)  # 保存观测形状
        self.goal_shapes = OrderedDict(goal_shapes) if goal_shapes is not None else OrderedDict()  # 保存目标形状
        self._is_goal_conditioned = len(self.goal_shapes) > 0  # 是否目标条件

        self.ac_dim = ac_dim  # 动作维度
        self.observation_horizon = observation_horizon  # 观测视野
        self.action_horizon = action_horizon  # 动作视野
        self.latent_dim = latent_dim  # 隐变量维度

        embed_dim = transformer_embed_dim  # 嵌入维度简写
        self.embed_dim = embed_dim  # 保存嵌入维度

        # Separate obs keys into image (3D: [C,H,W]) and low-dim (1D: [D,]).  # 将观测键分为图像与低维
        # Images bypass ObservationGroupEncoder and go through our own ResNet.  # 图像走自定义 ResNet
        # Low-dim obs go through ObservationGroupEncoder (which just concatenates them).  # 低维走分组编码器
        self.image_keys = []  # 图像观测键
        self.low_dim_keys = []  # 低维观测键
        for k, shape in self.obs_shapes.items():  # 遍历观测形状
            if len(shape) == 3:  # [C, H, W] — image observation  # 三维为图像
                self.image_keys.append(k)  # 记录图像键
            else:                # [D,] — low-dim observation (joint pos, gripper, etc.)  # 低维观测
                self.low_dim_keys.append(k)  # 记录低维键
        self.has_images = len(self.image_keys) > 0  # 是否含图像

        # Augmentation flags (set properly inside has_images block; defaults here for low-dim-only case)  # 增强开关默认值
        self._aug_crop_height = 0  # 默认不裁剪
        self._aug_crop_width = 0  # 默认不裁剪
        self._aug_color_jitter = False  # 默认不抖动颜色

        self.nets = nn.ModuleDict()  # 子网络字典
        self.params = nn.ParameterDict()  # 可学习参数字典

        # =====================================================================  # 低维观测编码器
        # Low-dim observation encoder  # 低维观测编码器
        # =====================================================================
        # ObservationGroupEncoder concatenates all low-dim obs into a single  # 拼接所有低维观测
        # vector (e.g. qpos[7] + grip_pos[3] + eef_quat[4] = 14-dim).  # 例如 14 维
        # Used by both the CVAE encoder and the proprio projection below.  # CVAE 与本体投影共用
        # Images are excluded here — they get their own ResNet pipeline.  # 图像在此排除
        low_dim_shapes = OrderedDict((k, self.obs_shapes[k]) for k in self.low_dim_keys)  # 低维观测形状
        observation_group_shapes = OrderedDict()  # 观测分组形状
        observation_group_shapes["obs"] = low_dim_shapes  # 观测组
        if self._is_goal_conditioned:  # 若目标条件
            observation_group_shapes["goal"] = OrderedDict(self.goal_shapes)  # 目标组

        self.nets["encoder"] = ObservationGroupEncoder(  # 观测分组编码器
            observation_group_shapes=observation_group_shapes,  # 分组形状
            encoder_kwargs=encoder_kwargs,  # 编码器参数
            feature_activation=None,  # 不使用特征激活
        )
        encoder_out_dim = self.nets["encoder"].output_shape()[0]  # 编码器输出维度

        # Project the concatenated proprio vector to transformer embedding dim.  # 将本体向量投影到嵌入维度
        # This becomes the "proprio token" in the DETR encoder input.  # 作为本体 token
        self.nets["proprio_proj"] = nn.Linear(encoder_out_dim, embed_dim)  # 线性投影

        # =====================================================================  # 图像骨干
        # Image backbone (only created when RGB observations are present)  # 仅有 RGB 时创建
        # =====================================================================
        if self.has_images:  # 若含图像
            import torchvision  # 延迟导入 torchvision
            from torchvision.ops.misc import FrozenBatchNorm2d  # 冻结的批归一化

            # ResNet18 conv layers (shared across all cameras, like original ACT).  # ResNet18 卷积层（相机共享）
            # children()[:-2] removes the final avgpool and fc layers, keeping  # 去掉最后池化与全连接
            # conv1 → bn1 → relu → maxpool → layer1 → layer2 → layer3 → layer4.  # 保留卷积主干
            # Output: [B, 512, h, w] where h,w depend on input image size.  # 输出特征图
            #
            # FrozenBatchNorm2d matches the original ACT backbone (backbone.py:94).  # 冻结 BN 与原版一致
            # It preserves pretrained BN statistics instead of updating them during  # 保留预训练统计量
            # fine-tuning, which is important when the backbone is pretrained.  # 微调时很重要
            resnet = torchvision.models.resnet18(  # 构造 ResNet18
                weights=(torchvision.models.ResNet18_Weights.DEFAULT if backbone_pretrained else None),  # 是否加载预训练
                replace_stride_with_dilation=[False, False, backbone_dilation],  # 空洞卷积设置
                norm_layer=FrozenBatchNorm2d,  # 使用冻结 BN
            )
            self.nets["backbone"] = nn.Sequential(*list(resnet.children())[:-2])  # 只保留卷积主干

            # 1x1 conv projects ResNet's 512 channels down to embed_dim.  # 1x1 卷积降到嵌入维度
            # After this, each spatial position is an embed_dim-dimensional token.  # 每个空间位置成为 token
            self.nets["input_proj"] = nn.Conv2d(512, embed_dim, kernel_size=1)  # 1x1 投影卷积

            # 2D sinusoidal position encoding so the transformer knows which  # 二维正弦位置编码
            # spatial position each image token came from (see PositionEmbeddingSine).  # 让 Transformer 知道位置
            self.position_encoding = PositionEmbeddingSine(  # 构造位置编码
                num_pos_feats=embed_dim // 2, normalize=True  # 半维度特征并归一化
            )

            # ImageNet normalization constants (registered as buffers so they  # ImageNet 归一化常量
            # move to the correct device automatically with .to(device)).  # 作为 buffer 自动迁移设备
            self.register_buffer(  # 注册均值 buffer
                'img_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # 均值
            )
            self.register_buffer(  # 注册标准差 buffer
                'img_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)  # 标准差
            )

            # ---- Image augmentation ----  # 图像增强
            # Applied directly here since images bypass ObservationGroupEncoder  # 因图像绕过编码器
            # and its obs_randomizer pipeline entirely.  # 直接在此处处理
            # Front camera: random crop during training, center crop during eval.  # 前相机训练随机裁剪
            # Wrist camera: center crop always (no random translation).  # 腕相机始终中心裁剪
            self._aug_crop_height = img_aug_crop_height  # 裁剪高度
            self._aug_crop_width = img_aug_crop_width  # 裁剪宽度
            if img_aug_crop_height > 0:  # 若配置裁剪
                from robomimic.models.obs_core import CropRandomizer  # 随机裁剪器
                self.nets["img_aug_crop"] = CropRandomizer(  # 构造裁剪器
                    input_shape=(3, 224, 224),  # 输入形状
                    crop_height=img_aug_crop_height,  # 裁剪高度
                    crop_width=img_aug_crop_width,  # 裁剪宽度
                    num_crops=1,  # 裁剪数量
                    pos_enc=False,  # 无位置编码
                )
            self._aug_color_jitter = img_aug_color_jitter  # 颜色抖动开关
            if img_aug_color_jitter:  # 若启用颜色抖动
                from robomimic.models.obs_core import ColorRandomizer  # 颜色随机化器
                self.nets["img_aug_color"] = ColorRandomizer(  # 构造颜色随机化器
                    input_shape=(3, 1, 1),  # dummy — shape only used for output_shape(), not forward()  # 占位形状
                    brightness=0.3,  # 亮度扰动
                    contrast=0.3,  # 对比度扰动
                    saturation=0.3,  # 饱和度扰动
                    hue=0.1,  # 色调扰动
                    num_samples=1,  # 采样数量
                )

        # =====================================================================  # DETR 编码器
        # DETR encoder (processes observation context)  # 处理观测上下文
        # =====================================================================
        # Learned position embeddings for the z token (index 0) and the proprio  # z 与本体 token 的可学习位置嵌入
        # token (index 1). Image tokens use sinusoidal 2D position encoding  # 图像 token 用正弦编码
        # instead. Matches original ACT's self.additional_pos_embed.  # 与原版一致
        self.nets["additional_pos_embed"] = nn.Embedding(2, embed_dim)  # 两个 token 的位置嵌入

        # Bidirectional self-attention encoder. Input is the sequence  # 双向自注意力编码器
        # [z_token, proprio_token, image_spatial_tokens...]. All tokens can  # 输入序列
        # attend to all others — no causal mask. Uses _DetrEncoderLayer which  # 无因果掩码
        # re-injects pos into Q and K at every layer, matching the original ACT  # 每层重注入位置
        # (transformer.py TransformerEncoderLayer.forward_post).  # 与原版一致
        self.nets["detr_encoder"] = nn.ModuleList([  # 编码器层列表
            _DetrEncoderLayer(embed_dim, transformer_num_heads, transformer_feedforward_dim,  # 构造编码器层
                              transformer_attn_dropout, transformer_activation)  # dropout 与激活
            for _ in range(detr_encoder_num_layers)  # 重复指定层数
        ])

        # =====================================================================  # DETR 解码器
        # DETR decoder (predicts action chunk)  # 预测动作块
        # =====================================================================
        # The decoder uses cross-attention: learned action query tokens attend  # 解码器用交叉注意力
        # to the encoder's output (memory) to extract the information they need.  # 从编码器输出提取信息
        # Each query corresponds to one timestep in the action chunk.  # 每个查询对应一个时间步
        # Uses _DetrDecoderLayer which re-injects pos and query_pos into Q and K  # 每层重注入位置
        # at every layer, matching the original ACT  # 与原版一致
        # (transformer.py TransformerDecoderLayer.forward_post).  # 对应原始实现
        self.nets["detr_decoder"] = nn.ModuleList([  # 解码器层列表
            _DetrDecoderLayer(embed_dim, transformer_num_heads, transformer_feedforward_dim,  # 构造解码器层
                              transformer_attn_dropout, transformer_activation)  # dropout 与激活
            for _ in range(transformer_num_layers)  # 重复指定层数
        ])
        self.nets["detr_decoder_norm"] = nn.LayerNorm(embed_dim)  # 解码器输出归一化

        # =====================================================================  # 动作查询与输出头
        # Action queries and output head  # 动作查询与输出头
        # =====================================================================
        # Fixed sinusoidal position encoding for the action query tokens,  # 动作查询的固定正弦位置编码
        # matching the original ACT paper (Fig. 11: "position embeddings (fixed)").  # 与原论文一致
        # Registered as a buffer — moves to the right device with the model but  # 作为 buffer 随模型迁移
        # is not a trainable parameter.  Shape: [1, Ta, embed_dim].  # 形状说明
        self.register_buffer(  # 注册查询位置编码 buffer
            'query_pos_embed',  # buffer 名
            get_sinusoid_encoding_table(action_horizon, embed_dim)  # 正弦位置编码表
        )

        # Final linear layer: project each query's output to action dimensions  # 最终线性层投影到动作维度
        self.nets["action_head"] = nn.Linear(embed_dim, ac_dim)  # 动作输出头

        # =====================================================================  # CVAE 编码器
        # CVAE encoder (training only — compresses action chunk into latent z)  # 仅训练时压缩动作块为 z
        # =====================================================================
        # The CVAE encoder is a separate small transformer encoder that takes  # CVAE 是独立小编码器
        # [CLS_token, proprio_embedding, action_embeddings...] and outputs  # 输入 token 序列
        # (mu, logvar) from the CLS token. This is unchanged from before.  # 从 CLS 输出均值与对数方差
        # Note: the CVAE only sees proprioception, not images — matching the  # CVAE 只看本体感知
        # original ACT paper which only feeds qpos to the CVAE encoder.  # 与原论文一致
        self.params["cvae_cls"] = nn.Parameter(torch.zeros(1, 1, embed_dim))  # CLS 可学习参数
        self.nets["cvae_obs_proj"] = nn.Linear(encoder_out_dim, embed_dim)  # 观测投影
        self.nets["cvae_action_proj"] = nn.Linear(ac_dim, embed_dim)  # 动作投影
        # Uses _DetrEncoderLayer (same as DETR encoder) so that sinusoidal  # 使用 DETR 编码器层
        # positional encoding is re-injected into Q and K at every layer,  # 每层重注入位置编码
        # matching the original ACT paper's CVAE encoder (detr_vae.py:104).  # 与原版一致
        self.nets["cvae_encoder"] = nn.ModuleList([  # CVAE 编码器层列表
            _DetrEncoderLayer(embed_dim, cvae_num_heads, cvae_feedforward_dim,  # 构造编码器层
                              cvae_dropout, "relu")  # dropout 与 relu 激活
            for _ in range(cvae_num_encoder_layers)  # 重复指定层数
        ])
        # Sinusoidal positional encoding for CVAE encoder tokens:  # CVAE 位置编码
        # [CLS, obs, action_0, ..., action_{Ta-1}] = 2 + Ta positions  # 共 2+Ta 个位置
        self.register_buffer(  # 注册 CVAE 位置表
            'cvae_pos_table',  # buffer 名
            get_sinusoid_encoding_table(2 + action_horizon, embed_dim)  # [1, 2+Ta, D]  # 位置编码表
        )
        # Project CLS output to 2*latent_dim, then split into mu and logvar  # 投影到 2*latent_dim 后拆分
        self.nets["cvae_latent_proj"] = nn.Linear(embed_dim, latent_dim * 2)  # 均值/方差投影
        # Project sampled latent z back to embed_dim for use as a token  # 将 z 投影回嵌入维度
        self.nets["cvae_latent_out_proj"] = nn.Linear(latent_dim, embed_dim)  # z 投影

        # =====================================================================  # 参数初始化
        # Parameter initialization  # 参数初始化
        # =====================================================================
        nn.init.normal_(self.params["cvae_cls"], mean=0.0, std=0.02)  # CLS 用正态初始化
        # Xavier uniform init for DETR encoder/decoder parameters, matching  # DETR 参数用 Xavier 初始化
        # the original ACT's Transformer._reset_parameters()  # 与原版一致
        for module in [self.nets["detr_encoder"], self.nets["detr_decoder"]]:  # 遍历编码器与解码器
            for p in module.parameters():  # 遍历参数
                if p.dim() > 1:  # 仅多维参数
                    nn.init.xavier_uniform_(p)  # Xavier 均匀初始化

    def output_shape(self, input_shape=None):  # 返回输出形状
        return [self.action_horizon, self.ac_dim]  # 动作视野 × 动作维度

    def _encode_cvae(self, obs_dict, actions):  # 运行 CVAE 编码器
        """
        Run the CVAE encoder on the current observation and the action chunk.
        Only uses low-dim (proprioception) observations, matching the original ACT.

        Args:
            obs_dict (dict): observation dict with leading dims [B, To, ...]
            actions (torch.Tensor): action chunk of shape [B, Ta, ac_dim]

        Returns:
            mu (torch.Tensor): [B, latent_dim]
            logvar (torch.Tensor): [B, latent_dim]
        """
        # Use current timestep (last, not first) and only low-dim obs  # 只用当前时刻与低维观测
        obs_current = {k: obs_dict[k][:, -1:] for k in self.low_dim_keys}  # 取最后时刻低维观测
        enc = TensorUtils.time_distributed(  # 时间维分布计算
            {"obs": obs_current, "goal": None}, self.nets["encoder"], inputs_as_kwargs=True  # 输入与编码器
        )
        enc = enc[:, 0, :]  # [B, encoder_out_dim]  # 去掉时间维

        B = enc.shape[0]  # 批大小
        obs_embed = self.nets["cvae_obs_proj"](enc).unsqueeze(1)   # [B, 1, D]  # 观测嵌入
        action_embed = self.nets["cvae_action_proj"](actions)       # [B, Ta, D]  # 动作嵌入
        cls = self.params["cvae_cls"].expand(B, -1, -1)             # [B, 1, D]  # 扩展 CLS token

        encoder_input = torch.cat([cls, obs_embed, action_embed], dim=1)  # [B, 2+Ta, D]  # 拼接输入序列

        # Convert to sequence-first [2+Ta, B, D] for _DetrEncoderLayer,  # 转为序列优先格式
        # which re-injects pos into Q and K at every layer (matching  # 每层重注入位置
        # the original ACT's CVAE encoder, detr_vae.py:100-104).  # 与原版一致
        encoder_input = encoder_input.permute(1, 0, 2)           # [2+Ta, B, D]  # 转置
        cvae_pos = self.cvae_pos_table.permute(1, 0, 2)          # [2+Ta, 1, D]  # 位置表转置
        for layer in self.nets["cvae_encoder"]:  # 逐层编码
            encoder_input = layer(encoder_input, pos=cvae_pos)  # 应用编码器层
        encoder_output = encoder_input.permute(1, 0, 2)          # [B, 2+Ta, D]  # 转回批优先
        cls_output = encoder_output[:, 0]                          # [B, D]  # 取 CLS 输出

        latent_info = self.nets["cvae_latent_proj"](cls_output)  # [B, 2*latent_dim]  # 投影
        mu = latent_info[:, :self.latent_dim]  # 均值
        logvar = latent_info[:, self.latent_dim:]  # 对数方差
        return mu, logvar  # 返回统计量

    def _decode(self, obs_dict, z_embed, goal_dict=None):  # DETR 解码流程
        """
        DETR-style decoding. The overall flow is:

        1. Encode proprioception (low-dim obs) into a single token
        2. Process each camera image through ResNet → 1x1 conv → spatial tokens
        3. Assemble all tokens: [z, proprio, cam1_spatial..., cam2_spatial...]
        4. Run bidirectional DETR encoder over all tokens (no causal mask)
        5. Run DETR decoder: action query tokens cross-attend to encoder output
        6. Project decoder outputs to action dimensions

        Only uses the current (most recent) timestep of observations, matching
        the original ACT paper. The observation_horizon of 10 from the config
        is not used here — only the current frame matters for this architecture.

        Args:
            obs_dict (dict): observation dict with leading dims [B, To, ...]
            z_embed (torch.Tensor): latent embedding [B, embed_dim]
                                    (sampled from CVAE during training, zeros at test time)
            goal_dict (dict): optional goal dict

        Returns:
            actions (torch.Tensor): predicted action chunk [B, Ta, ac_dim]
        """
        # Ensure a temporal dimension exists — during rollouts obs may arrive  # 确保存在时间维
        # without one if FrameStackWrapper isn't active yet  # 若未启用帧堆叠则补维
        # Pick a non-scalar key for the to_sequence check: scalars have  # 选非标量键做序列化判断
        # obs_shapes=() (len=0) and would cause the ndim comparison to fail.  # 标量会导致判断失败
        _cands = self.low_dim_keys or self.image_keys  # 候选观测键
        mod = next((k for k in _cands if len(self.obs_shapes.get(k, ())) > 0), _cands[0])  # 选第一个非标量键
        if obs_dict[mod].ndim - 1 == len(self.obs_shapes[mod]):  # 若缺少时间维
            obs_dict = TensorUtils.to_sequence(obs_dict)  # 补充时间维

        # ---- Step 1: Proprioception ----  # 步骤 1：本体感知
        # Take only the last timestep (current obs) and only low-dim keys.  # 仅取最后时刻低维观测
        # ObservationGroupEncoder concatenates them into one flat vector  # 编码器拼接为扁平向量
        # e.g. qpos[7] + grip_pos[3] + eef_quat[4] → [B, 14]  # 示例
        current_obs = {k: obs_dict[k][:, -1:] for k in self.low_dim_keys}  # 当前时刻低维观测
        enc = TensorUtils.time_distributed(  # 时间维分布计算
            {"obs": current_obs, "goal": goal_dict}, self.nets["encoder"], inputs_as_kwargs=True  # 编码
        )
        enc = enc[:, 0, :]  # [B, encoder_out_dim] — remove time dim  # 去掉时间维
        proprio_token = self.nets["proprio_proj"](enc)  # [B, embed_dim]  # 本体 token

        B = proprio_token.shape[0]  # 批大小

        # nn.Transformer uses sequence-first format: [seq_len, batch, embed_dim]  # 序列优先格式
        z_token = z_embed.unsqueeze(0)       # [1, B, embed_dim]  # z token
        proprio_token = proprio_token.unsqueeze(0)  # [1, B, embed_dim]  # 本体 token

        # Learned position embeddings for z (index 0) and proprio (index 1).  # z 与本体位置嵌入
        # These let the encoder distinguish between token types, since z and  # 区分 token 类型
        # proprio don't have spatial positions the way image tokens do.  # 本体无空间位置
        additional_pos = self.nets["additional_pos_embed"].weight.unsqueeze(1).expand(-1, B, -1)  # [2, B, D]  # 扩展位置嵌入

        if self.has_images:  # 若含图像
            # ---- Step 2: Process images through ResNet backbone ----  # 步骤 2：图像骨干
            all_cam_features = []  # 所有相机的特征
            all_cam_pos = []  # 所有相机的位置编码
            for cam_key in self.image_keys:  # 遍历相机
                # Current timestep image only: [B, C, H, W]  # 仅当前时刻图像
                img = obs_dict[cam_key][:, -1]  # 取当前帧

                # Crop augmentation: front camera gets random crop during training,  # 裁剪增强
                # wrist camera always gets center crop (preserves close-up alignment).  # 腕相机中心裁剪
                if self._aug_crop_height > 0:  # 若启用裁剪
                    is_wrist = "wrist" in cam_key  # 是否腕相机
                    if self.training and not is_wrist:  # 训练且非腕相机
                        img = self.nets["img_aug_crop"]._forward_in(img)  # 随机裁剪
                    else:  # 其他情况
                        img = self.nets["img_aug_crop"]._forward_in_eval(img)  # 中心裁剪

                # Color jitter: both cameras, training only  # 颜色抖动（仅训练）
                if self._aug_color_jitter and self.training:  # 启用且训练中
                    img = self.nets["img_aug_color"]._forward_in(img)  # 应用颜色抖动

                # Normalize to ImageNet statistics since ResNet expects this  # ImageNet 归一化
                img = (img - self.img_mean) / self.img_std  # 归一化

                # ResNet18 conv layers: [B, C, H, W] → [B, 512, h, w]  # ResNet 卷积
                # h, w are the spatial dims after all downsampling  # 下采样后的空间尺寸
                # e.g. 128×128 input → roughly 4×4 feature map  # 示例
                features = self.nets["backbone"](img)  # 提取特征

                # 1x1 conv: [B, 512, h, w] → [B, embed_dim, h, w]  # 1x1 投影
                # Each (i, j) position is now an embed_dim-dimensional token  # 每个位置成为 token
                features = self.nets["input_proj"](features)  # 投影到嵌入维度

                # 2D sinusoidal pos encoding: [1, embed_dim, h, w]  # 位置编码
                # Encodes (row, col) so the transformer knows where each token is  # 编码行列位置
                pos = self.position_encoding(features)  # 计算位置编码

                all_cam_features.append(features)  # 收集特征
                all_cam_pos.append(pos)  # 收集位置

            # Concatenate cameras along the width dimension, matching original  # 沿宽度拼接相机
            # ACT (detr_vae.py line 129). Treats multiple cameras as one wide  # 视作一张宽图
            # feature map — heights must match across cameras.  # 高度需一致
            src = torch.cat(all_cam_features, dim=3)  # [B, embed_dim, h, w*num_cams]  # 拼接特征
            pos = torch.cat(all_cam_pos, dim=3)        # [1, embed_dim, h, w*num_cams]  # 拼接位置

            # Flatten spatial dims into a sequence, convert to sequence-first  # 展平空间维为序列
            src = src.flatten(2).permute(2, 0, 1)                    # [H*W*cams, B, embed_dim]  # 序列化
            pos = pos.flatten(2).permute(2, 0, 1).expand(-1, B, -1)  # [H*W*cams, B, embed_dim]  # 序列化位置

            # Full encoder input: [z_token, proprio_token, img_token_0, ..., img_token_N]  # 完整编码器输入
            encoder_src = torch.cat([z_token, proprio_token, src], dim=0)  # 拼接输入
            encoder_pos = torch.cat([additional_pos, pos], dim=0)  # 拼接位置
        else:  # 无图像
            # Low-dim only (no images): encoder just sees z and proprio  # 仅 z 与本体
            encoder_src = torch.cat([z_token, proprio_token], dim=0)  # [2, B, embed_dim]  # 输入
            encoder_pos = additional_pos  # [2, B, embed_dim]  # 位置

        # ---- Step 3: DETR Encoder ----  # 步骤 3：DETR 编码器
        # pos is re-injected into Q and K (not V) at every layer, matching the  # 每层重注入位置
        # original ACT transformer.py. The content stream (src) is passed as V  # 内容流作为 V
        # unchanged so positional info doesn't corrupt semantic content.  # 位置不污染内容
        memory = encoder_src  # 编码器输入
        for layer in self.nets["detr_encoder"]:  # 逐层编码
            memory = layer(memory, pos=encoder_pos)  # [S, B, embed_dim]  # 应用编码层

        # ---- Step 4: DETR Decoder ----  # 步骤 4：DETR 解码器
        # tgt starts as zeros. query_pos and encoder pos are re-injected into  # 目标从零开始
        # Q and K at every layer — query_pos identifies which action timestep  # 查询位置标识时间步
        # each query is, encoder pos identifies where each memory token came from.  # 编码位置标识来源
        # query_pos_embed: [1, Ta, D] → [Ta, B, D] (sequence-first, expanded over batch)  # 查询位置扩展
        query_pos = self.query_pos_embed.squeeze(0).unsqueeze(1).expand(-1, B, -1)  # 查询位置
        tgt = torch.zeros(self.action_horizon, B, self.embed_dim, device=query_pos.device)  # 全零目标

        for layer in self.nets["detr_decoder"]:  # 逐层解码
            tgt = layer(tgt, memory, pos=encoder_pos, query_pos=query_pos)  # 应用解码层
        hs = self.nets["detr_decoder_norm"](tgt)  # [Ta, B, embed_dim]  # 输出归一化

        # ---- Step 5: Predict actions ----  # 步骤 5：预测动作
        hs = hs.permute(1, 0, 2)              # [B, Ta, embed_dim]  # 转回批优先
        actions = self.nets["action_head"](hs)  # [B, Ta, ac_dim]  # 输出动作
        return actions  # 返回动作块

    def forward_train(self, obs_dict, actions, goal_dict=None):  # 训练前向
        """
        Training forward pass. Uses the CVAE encoder to sample z from the action chunk,
        then decodes an action chunk conditioned on z.

        Args:
            obs_dict (dict): observation dict with leading dims [B, To, ...]
            actions (torch.Tensor): ground-truth action chunk [B, Ta, ac_dim]
            goal_dict (dict): optional goal dict

        Returns:
            a_hat (torch.Tensor): predicted action chunk [B, Ta, ac_dim]
            mu (torch.Tensor): CVAE encoder mean [B, latent_dim]
            logvar (torch.Tensor): CVAE encoder log-variance [B, latent_dim]
        """
        mu, logvar = self._encode_cvae(obs_dict, actions)  # 编码得到均值与对数方差
        z = reparametrize(mu, logvar)  # 重参数化采样
        z_embed = self.nets["cvae_latent_out_proj"](z)  # 投影为 token 嵌入
        a_hat = self._decode(obs_dict, z_embed, goal_dict=goal_dict)  # 解码预测动作
        return a_hat, mu, logvar  # 返回预测与统计量

    def forward(self, obs_dict, goal_dict=None):  # 推理前向
        """
        Inference forward pass. Uses z=0 (no CVAE encoder).

        Args:
            obs_dict (dict): observation dict with leading dims [B, To, ...]
            goal_dict (dict): optional goal dict

        Returns:
            actions (torch.Tensor): predicted action chunk [B, Ta, ac_dim]
        """
        mod = self.low_dim_keys[0] if self.low_dim_keys else self.image_keys[0]  # 选取一个观测键
        B = obs_dict[mod].shape[0]  # 批大小
        z = torch.zeros(B, self.latent_dim, device=obs_dict[mod].device)  # 推理时隐变量为零
        z_embed = self.nets["cvae_latent_out_proj"](z)  # 投影为零嵌入
        return self._decode(obs_dict, z_embed, goal_dict=goal_dict)  # 解码预测

    def _to_string(self):  # 返回网络描述的字符串
        return (  # 拼接维度信息
            f"action_dim={self.ac_dim}, obs_horizon={self.observation_horizon}, "  # 动作与观测视野
            f"action_horizon={self.action_horizon}"  # 动作视野
        )
