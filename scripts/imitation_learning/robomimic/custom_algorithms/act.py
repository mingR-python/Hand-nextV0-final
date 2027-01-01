"""
Implementation of ACT (Action Chunking with Transformers).

Reference: "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware"
           Zhao et al., RSS 2023

The L1 + KL loss and the temporal ensembling in get_action follow the original ACT
code (https://github.com/tonyzhaozh/act, policy.py and imitate_episodes.py),
Copyright (c) 2023 Tony Z. Zhao, MIT License (LICENSE-ACT in this folder). Modified
by the DexSuite authors, see NOTICE in this folder.

Lives here (not in a robomimic checkout) so pulling this branch is enough to run
ACT -- registry.py's register_custom_algorithms() auto-imports this file, which
triggers the @register_algo_factory_func/ALGO_NAME registration below.
"""
# 模块文档字符串：ACT（Action Chunking with Transformers，动作分块 Transformer）的实现。
# 参考文献："Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware"，Zhao 等人，RSS 2023。
# get_action 中的 L1+KL 损失与时序集成沿用了原始 ACT 代码
# （https://github.com/tonyzhaozh/act，policy.py 和 imitate_episodes.py），
# 版权 (c) 2023 Tony Z. Zhao，MIT 许可证（本目录下的 LICENSE-ACT）。由 DexSuite 作者修改，
# 详见本目录下的 NOTICE。本文件放在此处（而非 robomimic 仓库内），使拉取本分支即可运行 ACT——
# registry.py 的 register_custom_algorithms() 会自动导入本文件，从而触发下方的
# @register_algo_factory_func/ALGO_NAME 注册。

from collections import OrderedDict  # 导入有序字典，用于按插入顺序保存预测/损失等信息

import torch  # 导入 PyTorch 张量运算库
import torch.nn.functional as F  # 导入 PyTorch 函数式接口（如 L1 损失）

import robomimic.utils.obs_utils as ObsUtils  # 导入 robomimic 观测工具（图像处理、归一化等）
import robomimic.utils.tensor_utils as TensorUtils  # 导入 robomimic 张量工具（转设备、转 float、detach 等）
import robomimic.utils.torch_utils as TorchUtils  # 导入 robomimic 的 torch 工具（优化器、学习率调度、反向传播等）
from robomimic.algo import register_algo_factory_func, PolicyAlgo  # 导入算法注册装饰器与策略算法基类

from . import act_nets as ACTNets  # 导入本包的 ACT 网络定义模块


def _robust_image_processor(obs):  # 定义鲁棒的图像预处理函数，输入观测 obs
    """
    Image processor that handles both [0, 255] inputs (from HDF5 datasets)
    and [0, 1] inputs (from DexSuite env which pre-normalizes).

    The default robomimic processor always divides by 255, which causes
    double-normalization when the env already returns [0, 1] images.
    """
    # 文档字符串：能同时处理 [0,255] 输入（来自 HDF5 数据集）与 [0,1] 输入（来自已预归一化的 DexSuite 环境）的图像处理器。
    # robomimic 默认处理器总是除以 255，当环境已经返回 [0,1] 图像时会造成双重归一化。
    obs = TensorUtils.to_float(obs)  # 将观测转换为浮点类型
    # Check if images are already in [0, 1] range.  A max > 1 means
    # they are still in the uint8 / [0, 255] convention.
    # 检查图像是否已处于 [0,1] 区间；最大值大于 1 说明仍是 uint8 / [0,255] 约定
    if obs.max() > 1.0:  # 若观测最大值超过 1.0
        obs = obs / 255.0  # 则除以 255 归一化到 [0,1]
    obs = obs.clip(0.0, 1.0)  # 将数值裁剪到 [0,1] 区间
    obs = ObsUtils.batch_image_hwc_to_chw(obs)  # 将图像从 HWC 通道顺序转为 CHW（符合 PyTorch 约定）
    return obs  # 返回处理后的观测


# Register once at import time so training and rollout use the same processor
# (only differs from the default by the conditional /255).
# 在导入时注册一次，使训练与 rollout 使用同一个处理器（与默认仅差在条件性的 /255）
ObsUtils.ImageModality.set_obs_processor(processor=_robust_image_processor)  # 用鲁棒处理器替换图像模态的默认观测处理器


# hdf5_normalize_obs + cameras: SequenceDataset computes obs stats AFTER HWC->CHW,
# but RolloutPolicy normalizes BEFORE that conversion -- stats are CHW, rollout data
# is HWC, so normalize_dict's shape assertion fires the first time a rollout starts
# (training looks fine for however many epochs, since its own path is self-consistent).
# Fix is to never normalize image keys at all, not to reconcile the shapes -- images
# already have their own normalization (the /255 above, ImageNet stats in the
# pretrained backbone); scaling them again by per-pixel dataset stats would silently
# double-normalize. Also fixes bc/bc_transformer/diffusion_policy, which hit the same
# thing the moment they roll out with cameras and hdf5_normalize_obs on.
# 关于 hdf5_normalize_obs + 相机：SequenceDataset 在 HWC→CHW 之后才计算观测统计量，
# 但 RolloutPolicy 在该转换之前就归一化——统计量是 CHW 的，而 rollout 数据是 HWC 的，
# 因此第一次 rollout 启动时 normalize_dict 的形状断言会触发（训练看起来正常，因为其自身路径自洽）。
# 修复方法是完全不归一化图像键，而非调和形状——图像已有自己的归一化（上面的 /255、预训练骨干中的 ImageNet 统计），
# 再按逐像素数据集统计量缩放会悄悄双重归一化。此修复也一并解决 bc/bc_transformer/diffusion_policy，
# 它们在开启相机与 hdf5_normalize_obs 后 rollout 时会遇到同样问题。
_orig_normalize_dict = ObsUtils.normalize_dict  # 保存 robomimic 原始的 normalize_dict 函数引用


def _is_image_like(key):  # 定义判断某观测键是否为图像类型的函数
    # .get() (not key_is_obs_modality()) so action keys like "action/eef_pos" -- not in
    # OBS_KEYS_TO_MODALITIES -- pass through as False instead of getting silently
    # registered as low_dim with a warning printed per DataLoader worker per epoch.
    # 使用 .get()（而非 key_is_obs_modality()），使 "action/eef_pos" 这类不在 OBS_KEYS_TO_MODALITIES 中的动作键
    # 直接返回 False，而不是被悄悄注册为 low_dim 并在每个 epoch 每个 DataLoader worker 打印警告。
    return ObsUtils.OBS_KEYS_TO_MODALITIES.get(key) in ("rgb", "depth")  # 返回该键的模态是否为 rgb 或 depth


def _normalize_skipping_images(dict, normalization_stats):  # 定义跳过图像键的归一化函数，输入字典与归一化统计量
    """ObsUtils.normalize_dict, but rgb/depth keys pass through untouched."""  # 文档字符串：类似 normalize_dict，但 rgb/depth 键原样通过
    to_norm = {k: v for k, v in dict.items() if not _is_image_like(k)}  # 筛出需要归一化的非图像键字典
    if len(to_norm) == len(dict):  # 若没有图像键（全部都需要归一化）
        return _orig_normalize_dict(dict, normalization_stats)  # 直接调用原始归一化函数
    if not to_norm:  # 若全是图像键（没有需要归一化的键）
        return dict  # 原样返回
    normed = _orig_normalize_dict(to_norm, normalization_stats)  # 对非图像键执行原始归一化
    out = {k: v for k, v in dict.items()}  # 复制原字典到输出
    out.update(normed)  # 用归一化后的非图像键更新输出字典
    return out  # 返回结果字典


ObsUtils.normalize_dict = _normalize_skipping_images  # 用跳过图像的版本替换 robomimic 的 normalize_dict（猴子补丁）


@register_algo_factory_func("act")  # 用注册装饰器把 "act" 名称绑定到下面的工厂函数
def algo_config_to_class(algo_config):  # 定义从配置到算法类的工厂函数
    return ACT, {}  # 返回 ACT 类与空的额外参数字典


class ACT(PolicyAlgo):  # 定义 ACT 算法类，继承 robomimic 的策略算法基类
    """
    ACT training: a CVAE encoder compresses the action chunk into a latent z
    during training; the transformer decoder predicts the action chunk conditioned
    on observations and z. At test time z=0 and actions are returned one per call
    from a pre-computed chunk (action buffer).
    """
    # 文档字符串：ACT 训练时用 CVAE 编码器把动作分块压缩为潜变量 z；
    # transformer 解码器在观测与 z 的条件下预测动作分块。测试时 z=0，
    # 每次调用从预先计算好的分块（动作缓冲区）返回一个动作。

    def _create_networks(self):  # 定义创建网络的钩子方法
        self.nets["policy"] = ACTNets.ActionChunkingTransformerActorNetwork(  # 实例化动作分块 Transformer 策略网络并存入 self.nets
            obs_shapes=self.obs_shapes,  # 传入观测形状
            ac_dim=self.ac_dim,  # 传入动作维度
            observation_horizon=self.algo_config.horizon.observation_horizon,  # 传入观测时间窗
            action_horizon=self.algo_config.horizon.action_horizon,  # 传入动作时间窗
            transformer_embed_dim=self.algo_config.transformer.embed_dim,  # 传入 Transformer 嵌入维度
            transformer_num_layers=self.algo_config.transformer.num_layers,  # 传入 Transformer 层数
            transformer_num_heads=self.algo_config.transformer.num_heads,  # 传入注意力头数
            transformer_feedforward_dim=self.algo_config.transformer.feedforward_dim,  # 传入前馈网络维度
            transformer_emb_dropout=self.algo_config.transformer.emb_dropout,  # 传入嵌入 dropout
            transformer_attn_dropout=self.algo_config.transformer.attn_dropout,  # 传入注意力 dropout
            transformer_block_output_dropout=self.algo_config.transformer.block_output_dropout,  # 传入块输出 dropout
            transformer_sinusoidal_embedding=self.algo_config.transformer.sinusoidal_embedding,  # 传入是否使用正弦位置编码
            transformer_activation=self.algo_config.transformer.activation,  # 传入激活函数
            transformer_nn_parameter_for_timesteps=self.algo_config.transformer.nn_parameter_for_timesteps,  # 传入时间步是否用可学习参数
            goal_shapes=self.goal_shapes,  # 传入目标（goal）形状
            encoder_kwargs=ObsUtils.obs_encoder_kwargs_from_config(self.obs_config.encoder),  # 根据观测编码器配置生成编码器参数
            latent_dim=self.algo_config.cvae.latent_dim,  # 传入 CVAE 潜变量维度
            cvae_num_encoder_layers=self.algo_config.cvae.num_encoder_layers,  # 传入 CVAE 编码器层数
            detr_feedforward_dim=self.algo_config.transformer.feedforward_dim,  # 传入 DETR 前馈维度（复用 transformer 前馈维度）
            backbone_pretrained=self.algo_config.backbone.pretrained,  # 传入骨干是否使用预训练权重
            backbone_dilation=self.algo_config.backbone.dilation if "dilation" in self.algo_config.backbone else False,  # 传入骨干膨胀卷积开关（旧配置缺省时默认 False）
            img_aug_crop_height=self.algo_config.augmentation.crop_height,  # 传入图像增强裁剪高度
            img_aug_crop_width=self.algo_config.augmentation.crop_width,  # 传入图像增强裁剪宽度
            img_aug_color_jitter=self.algo_config.augmentation.color_jitter,  # 传入图像增强颜色抖动开关
        )  # 结束网络构造调用
        self._action_buffer = []  # 初始化动作缓冲区为空列表（用于时序集成）
        self.nets = self.nets.float().to(self.device)  # 将网络转为 float 并移动到训练设备

    def _create_optimizers(self):  # 定义创建优化器的钩子方法
        """
        Override base class to use separate learning rates for the ResNet
        backbone (lower) and everything else (higher), matching the original
        ACT paper (detr/main.py:80-88).
        """
        # 文档字符串：重写基类方法，为 ResNet 骨干（较低学习率）与其余部分（较高学习率）使用不同学习率，
        # 与原始 ACT 论文一致（detr/main.py:80-88）。
        self.optimizers = dict()  # 初始化优化器字典
        self.lr_schedulers = dict()  # 初始化学习率调度器字典
        self.step_lr_schedulers_every_batch = dict()  # 初始化“每个 batch 步进调度器”标志字典

        for k in self.optim_params:  # 遍历各网络的优化参数键
            if k not in self.nets:  # 若该键没有对应网络
                continue  # 跳过

            self.step_lr_schedulers_every_batch[k] = self.optim_params[k].learning_rate.get(  # 读取是否每个 batch 步进学习率调度器
                "step_every_batch", False  # 默认 False（按 epoch 步进）
            )  # 结束赋值

            if k == "policy":  # 对策略网络特殊处理（骨干与非骨干不同学习率）
                lr = self.optim_params[k]["learning_rate"]["initial"]  # 取初始学习率
                wd = self.optim_params[k]["regularization"]["L2"]  # 取 L2 权重衰减
                try:  # 尝试读取骨干学习率乘数
                    lr_mult = self.algo_config.backbone.lr_multiplier  # 从配置读取骨干学习率乘数
                except RuntimeError:  # 若配置中无该键（锁定或缺失）
                    lr_mult = 1.0  # 默认乘数 1.0

                backbone_params = []  # 初始化骨干参数列表
                non_backbone_params = []  # 初始化非骨干参数列表
                for name, param in self.nets[k].named_parameters():  # 遍历策略网络所有具名参数
                    if "backbone" in name:  # 若参数名含 backbone
                        backbone_params.append(param)  # 归入骨干参数
                    else:  # 否则
                        non_backbone_params.append(param)  # 归入非骨干参数

                param_groups = [  # 构造参数分组列表
                    {"params": non_backbone_params},  # 非骨干参数用全局学习率
                    {"params": backbone_params, "lr": lr * lr_mult},  # 骨干参数用乘数后的较低学习率
                ]  # 结束列表
                self.optimizers[k] = torch.optim.AdamW(  # 用 AdamW 创建策略优化器
                    param_groups, lr=lr, weight_decay=wd  # 传入参数分组、全局学习率与权重衰减
                )  # 结束调用
            else:  # 非策略网络
                self.optimizers[k] = TorchUtils.optimizer_from_optim_params(  # 用 robomimic 工具按优化参数创建优化器
                    net_optim_params=self.optim_params[k], net=self.nets[k]  # 传入优化参数与对应网络
                )  # 结束调用

            self.lr_schedulers[k] = TorchUtils.lr_scheduler_from_optim_params(  # 用 robomimic 工具按优化参数创建学习率调度器
                net_optim_params=self.optim_params[k],  # 传入优化参数
                net=self.nets[k],  # 传入对应网络
                optimizer=self.optimizers[k],  # 传入对应优化器
            )  # 结束调用

    def process_batch_for_training(self, batch):  # 定义训练前处理一个 batch 的方法
        To = self.algo_config.horizon.observation_horizon  # 取观测时间窗（当前帧数）
        Ta = self.algo_config.horizon.action_horizon  # 取动作时间窗（动作分块长度）
        input_batch = dict()  # 初始化输入批次字典
        input_batch["obs"] = {k: batch["obs"][k][:, :To] for k in batch["obs"]}  # 只取前 To 帧观测（只用正确的观测集合）
        input_batch["goal_obs"] = batch.get("goal_obs", None)   # 取目标观测（若无则为 None）；todo：待确认是否可移除
        input_batch["actions"] = batch["actions"][:, (To-1):(To-1+Ta)]  # 取从当前时间步开始、长度为 Ta 的未来动作分块
        return TensorUtils.to_float(TensorUtils.to_device(input_batch, self.device))  # 把输入批次移到设备并转 float 后返回

    def train_on_batch(self, batch, epoch, validate=False):  # 定义单个 batch 训练（或验证）方法
        with TorchUtils.maybe_no_grad(no_grad=validate):  # 验证时关闭梯度计算
            info = super().train_on_batch(batch, epoch, validate=validate)  # 调用父类训练逻辑得到基础信息字典
            predictions = self._forward_training(batch, validate=validate)  # 前向传播得到预测
            losses = self._compute_losses(predictions, batch, epoch)  # 根据预测计算损失
            info["predictions"] = TensorUtils.detach(predictions)  # 将预测 detach 后存入信息字典
            info["losses"] = TensorUtils.detach(losses)  # 将损失 detach 后存入信息字典
            if not validate:  # 若处于训练模式
                info.update(self._train_step(losses))  # 执行反向传播与优化器步进，并把结果合并进信息字典
        return info  # 返回信息字典

    def _cfg(self, path, default):  # 定义按点路径读取嵌套配置、缺失时回退默认值的方法
        """Read a nested algo_config value, falling back when an older config lacks the key.

        Config.__getitem__ raises when locked but returns an empty Config when unlocked, and an
        empty Config is falsy -- so a missing boolean key would otherwise read as False rather
        than as absent. Both misses are mapped to @default here.
        """
        # 文档字符串：读取嵌套的 algo_config 值，旧配置缺少该键时回退默认值。
        # Config.__getitem__ 在锁定时抛异常，未锁定时返回空 Config；空 Config 为假值——
        # 因此缺失的布尔键否则会被读作 False 而非“缺失”。这里把两种缺失都映射为 @default。
        node = self.algo_config  # 从算法配置根节点开始
        for part in path.split("."):  # 按点号逐层拆分路径并遍历
            if not isinstance(node, dict) or part not in node:  # 若当前节点不是字典或缺少该键
                return default  # 返回默认值
            node = node[part]  # 进入下一层配置节点
        return default if isinstance(node, dict) else node  # 最终节点是字典则回退默认值，否则返回该值

    def _forward_training(self, batch, validate=False):  # 定义训练前向传播方法
        try:  # 尝试读取 CVAE 是否启用
            cvae_enabled = self.algo_config.cvae.enabled  # 读取配置中的 CVAE 开关
        except RuntimeError:  # 若配置缺少该键
            cvae_enabled = True  # 默认启用
        if validate or not cvae_enabled:  # 若处于验证模式或 CVAE 被完全禁用
            # z=0 path: used for validation (to measure deployment-time L1) and when
            # CVAE is disabled entirely (z=0 at both train and test time, no KL loss).
            # z=0 路径：用于验证（度量部署时 L1），以及 CVAE 完全禁用时（训练与测试时均 z=0，无 KL 损失）
            a_hat = self.nets["policy"](  # 调用策略网络（推理模式）得到动作预测
                obs_dict=batch["obs"], goal_dict=batch["goal_obs"],  # 传入观测与目标观测
            )  # 结束调用
            return OrderedDict(actions=a_hat)  # 返回仅含动作预测的有序字典
        a_hat, mu, logvar = self.nets["policy"].forward_train(  # 调用策略网络的训练前向，返回动作、均值与对数方差
            obs_dict=batch["obs"],  # 传入观测
            actions=batch["actions"],  # 传入真实动作（用于 CVAE 编码器）
            goal_dict=batch["goal_obs"],  # 传入目标观测
        )  # 结束调用
        return OrderedDict(actions=a_hat, mu=mu, logvar=logvar)  # 返回动作、均值、对数方差的有序字典

    def _compute_losses(self, predictions, batch, epoch=0):  # 定义损失计算方法
        l1_loss = F.l1_loss(predictions["actions"], batch["actions"])  # 计算预测动作与真实动作的 L1 损失
        if "mu" not in predictions:  # 若预测中无 mu（即 z=0 验证路径）
            # z=0 validation path — no posterior, no KL term.
            # z=0 验证路径：无后验、无 KL 项
            return OrderedDict(l1_loss=l1_loss, action_loss=l1_loss)  # 动作损失即 L1 损失
        mu, logvar = predictions["mu"], predictions["logvar"]  # 取出 CVAE 后验均值与对数方差
        kl_loss = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()  # 计算 KL 散度损失（标准高斯近似公式）
        warmup = self.algo_config.cvae.kl_warmup_epochs  # 取 KL 权重线性升温 epoch 数
        cycle = self.algo_config.cvae.kl_cycle_epochs  # 取 KL 权重循环退火周期
        if cycle > 0 and warmup > 0:  # 若同时开启循环与升温
            epoch_in_cycle = epoch % cycle  # 计算当前 epoch 在循环内的位置
            kl_weight = self.algo_config.cvae.kl_weight * min(1.0, epoch_in_cycle / warmup)  # 按循环内升温进度缩放 KL 权重
        elif warmup > 0:  # 否则若仅开启升温
            kl_weight = self.algo_config.cvae.kl_weight * min(1.0, epoch / warmup)  # 按全局升温进度缩放 KL 权重
        else:  # 若都不开启
            kl_weight = self.algo_config.cvae.kl_weight  # 直接使用完整 KL 权重
        action_loss = l1_loss + kl_weight * kl_loss  # 总动作损失 = L1 损失 + 加权 KL 损失
        return OrderedDict(l1_loss=l1_loss, kl_loss=kl_loss, action_loss=action_loss)  # 返回三类损失

    def _train_step(self, losses):  # 定义训练步进（反向传播）方法
        info = OrderedDict()  # 初始化信息有序字典
        info["policy_grad_norms"] = TorchUtils.backprop_for_loss(  # 对策略网络执行反向传播并记录梯度范数
            net=self.nets["policy"],  # 传入策略网络
            optim=self.optimizers["policy"],  # 传入策略优化器
            loss=losses["action_loss"],  # 传入总动作损失
            max_grad_norm=self.global_config.train.max_grad_norm,  # 传入梯度裁剪阈值
        )  # 结束调用
        return info  # 返回信息字典

    def get_action(self, obs_dict, goal_dict=None):  # 定义推理时获取动作的方法
        assert not self.nets.training  # 断言网络处于评估模式（非训练态）
        Ta = self.algo_config.horizon.action_horizon  # 取动作时间窗（分块长度）

        # Query policy at every step and store the predicted chunk.
        # 每一步都查询策略并存储预测出的动作分块
        action_chunk = self.nets["policy"](obs_dict, goal_dict=goal_dict)  # 调用策略网络得到动作分块，形状 [1, Ta, ac_dim]
        if not self._cfg("temporal_ensemble.enabled", True):  # 若未启用时序集成
            # No blending: execute the freshest prediction for the current step.
            # 不做融合：直接执行当前步最新的预测
            return action_chunk[:, 0, :]  # 返回分块中第一个时间步的动作
        self._action_buffer.append(action_chunk)  # 把当前分块追加到动作缓冲区
        if len(self._action_buffer) > Ta:  # 若缓冲区长度超过时间窗
            self._action_buffer.pop(0)  # 弹出最旧的分块

        # Temporal ensembling: matches paper's imitate_episodes.py lines 251-259.
        # buffer[0]=oldest, buffer[n-1]=newest.
        # recency_bias=False (paper default): oldest chunk weighted highest.
        # recency_bias=True: newest chunk weighted highest.
        # 时序集成：与论文 imitate_episodes.py 第 251-259 行一致。
        # buffer[0] 最旧，buffer[n-1] 最新。
        # recency_bias=False（论文默认）：最旧分块权重最高。
        # recency_bias=True：最新分块权重最高。
        k = self.algo_config.temporal_ensemble.k  # 取指数衰减率
        recency_bias = self.algo_config.temporal_ensemble.recency_bias  # 取最新偏向开关
        n = len(self._action_buffer)  # 取缓冲区当前长度
        actions, weights = [], []  # 初始化动作列表与权重列表
        for i in range(n):  # 遍历缓冲区中的每个分块
            chunk = self._action_buffer[i]       # 取第 i 个分块（i=0 最旧，i=n-1 最新）
            step_in_chunk = n - 1 - i            # 计算该分块内取哪个时间步（最旧取最后一步，最新取第 0 步）
            actions.append(chunk[:, step_in_chunk, :])  # 从分块中取出对应时间步的动作并收集
            decay_i = (n - 1 - i) if recency_bias else i  # 按偏向确定衰减指数（最新偏向时最新分块衰减最小）
            weights.append(torch.exp(torch.tensor(-k * decay_i, dtype=torch.float32)))  # 计算指数衰减权重并收集

        weights = torch.stack(weights).to(action_chunk.device)  # 把权重列表堆叠成张量并移到动作所在设备
        weights = weights / weights.sum()  # 对权重归一化，使总和为 1
        return sum(weights[i] * actions[i] for i in range(n))  # 加权求和各分块动作，返回集成后的动作

    def reset(self):  # 定义重置方法
        self._action_buffer = []  # 清空动作缓冲区

    def log_info(self, info):  # 定义日志信息处理方法
        log = super().log_info(info)  # 调用父类生成基础日志
        log["Loss"] = info["losses"]["action_loss"].item()  # 记录总动作损失
        log["L1_Loss"] = info["losses"]["l1_loss"].item()  # 记录 L1 损失
        if "kl_loss" in info["losses"]:  # 若存在 KL 损失
            log["KL_Loss"] = info["losses"]["kl_loss"].item()  # 记录 KL 损失
        if "policy_grad_norms" in info:  # 若存在策略梯度范数
            log["Policy_Grad_Norms"] = info["policy_grad_norms"]  # 记录策略梯度范数
        return log  # 返回日志字典
