# Copyright 2026 Limx Dynamics / (project-specific config)
#
# 本任务：带随机扰动的精准插入（robosuite NutAssemblyRound，螺母套柱）
# D 特权位姿消融：state 8→11 维（+螺母 x/y + 把手 yaw），数据=特权 clean 300 + 特权 noise 600，stats=契约⑤v3；其余与 mainline 完全一致
# π0.5 (pi05_base) + LoRA 微调配置。
#
# 来源：configs/pi05/pi05_paligemma_ur3_full_finetune.py 的 pi05_base 配方
#   - 状态离散进 prompt（PreparePromptWithState），图像 [-1, 1]（SimpleNormalizeImages）
#   - tokenizer = checkpoints/pi05_base（PretrainedTokenizer），max_len=64（本任务 prompt 仅 44~47 token）
#   - 动作 H=50（pi05_base 的 action_horizon），ori_action_dim=7，loss 32 维
# 差异：
#   - 数据集 = ./datasets/nut_insert_lerobotv2.1_v2p,./datasets/nut_insert_lerobotv2.1_v2np（FluxVLA 视频版 LeRobot v2.1）
#   - 归一化 = 契约 ⑤ 固定的 min/max（min_max；状态离散进 prompt 需要落在 [-1,1]，
#     mean/std 会让约三分之一的状态值被 digitize 截断；动作 3/4 维恒 0 由 zero_constant_min_max_dims 处理），不重算
#   - LoRA：rank 32 / alpha 64 / 冻结主干 + 训练动作投影层
#   - 单卡 4090：DDPTrainRunner、bs 4×累积 2（等效 8）、梯度检查点、bf16 冻结主干 +
#     fp32 LoRA/动作投影层（openpi_fp32_flow）
import json

# 契约 ⑤ 统计量（来自 data/stats/norm_stats.json，原样嵌入；不要在这里重算）
_NUT_INSERT_STATS = {'nut_insert': {'proprio': {'mean': [-0.1660869206478407,
                                     0.6051043738538536,
                                     -0.10196469765234402,
                                     -2.1829937738338434,
                                     0.2041620654679761,
                                     2.8151174096358895,
                                     0.44303762432872085,
                                     0.050236986158258126,
                                     -0.035412618052873324,
                                     -0.15190419386936227,
                                     -0.15354800182438788],
                            'std': [0.21360976073099555,
                                    0.24617315507934923,
                                    0.1804131176041227,
                                    0.48325665150210323,
                                    0.38222942684076666,
                                    0.3450121213967587,
                                    1.3637692218025188,
                                    0.0236324618750231,
                                    0.12442226511526541,
                                    0.0398460740483824,
                                    2.0053599681879124],
                            'min': [-1.227734088897705,
                                    0.1343410164117813,
                                    -0.8205580115318298,
                                    -2.8232553005218506,
                                    -2.038588285446167,
                                    1.6230520009994507,
                                    -2.182091236114502,
                                    0.03002534806728363,
                                    -0.17173492908477783,
                                    -0.2736905813217163,
                                    -3.141566038131714],
                            'max': [0.8028261065483093,
                                    1.5476758480072021,
                                    0.7364654541015625,
                                    -0.220720574259758,
                                    2.144609212875366,
                                    3.7528793811798096,
                                    2.8980963230133057,
                                    0.08040463924407959,
                                    0.2776350975036621,
                                    -0.04997057095170021,
                                    3.1415903568267822]},
                'action': {'mean': [0.06096291960676927,
                                    -0.019291836964867297,
                                    0.00045125811180653344,
                                    0.0,
                                    0.0,
                                    -0.0005210335248982565,
                                    0.16914120145412662],
                           'std': [0.13020401094572653,
                                   0.10586843923581486,
                                   0.1066181749489253,
                                   0.0,
                                   0.0,
                                   0.14586475675634908,
                                   0.9855918292937774],
                           'min': [-0.39031341671943665,
                                   -0.9705415368080139,
                                   -0.4418814778327942,
                                   0.0,
                                   0.0,
                                   -1.0,
                                   -1.0],
                           'max': [0.5284544825553894,
                                   0.3399604260921478,
                                   0.552612841129303,
                                   0.0,
                                   0.0,
                                   1.0,
                                   1.0]},
                '__source__': 'data/stats_v3/norm_stats.json (contract #5 v3: 900 priv demos / 222264 frames / 10Hz)'}}

model = dict(
    type='PI05FlowMatching',
    llm_backbone=dict(
        type='ConditionGemmaModel',
        adarms_cond_dim=None,
        attention_bias=False,
        attention_dropout=0.0,
        bos_token_id=2,
        eos_token_id=1,
        head_dim=256,
        hidden_act='gelu_pytorch_tanh',
        hidden_activation='gelu_pytorch_tanh',
        hidden_size=2048,
        initializer_range=0.02,
        intermediate_size=16384,
        max_position_embeddings=8192,
        model_type='gemma',
        num_attention_heads=8,
        num_hidden_layers=18,
        num_key_value_heads=1,
        rms_norm_eps=1e-06,
        rope_theta=10000.0,
        torch_dtype='float32',
        use_cache=True,
        vocab_size=257152,
    ),
    vision_backbone=dict(
        type='SigLIPViTBackbone',
        vision_backbone_id='siglip_224',
        openpi_stem_fp32=True,
        vision_config=dict(
            attention_dropout=0.0,
            hidden_act='gelu_pytorch_tanh',
            hidden_size=1152,
            image_size=224,
            intermediate_size=4304,
            layer_norm_eps=1e-06,
            model_type='siglip_vision_model',
            num_attention_heads=16,
            num_channels=3,
            num_hidden_layers=27,
            patch_size=14,
            projection_dim=2048,
            projector_hidden_act='gelu_fast',
            torch_dtype='float32',
            vision_use_head=False,
        ),
    ),
    projector=dict(
        type='LinearProjector',
        in_dim=1152,
        out_dim=2048,
    ),
    proj_width=1024,
    n_action_steps=50,
    action_in_proj=dict(type='LinearProjector', in_dim=32, out_dim=1024),
    action_out_proj=dict(type='LinearProjector', in_dim=1024, out_dim=32),
    time_mlp_in=dict(type='LinearProjector', in_dim=1024, out_dim=1024),
    time_mlp_out=dict(type='LinearProjector', in_dim=1024, out_dim=1024),
    # Match the OpenPI-aligned RoboCasa flow-matching objective.
    time_sampler='beta',
    time_beta_alpha=1.5,
    time_beta_beta=1.0,
    openpi_fp32_flow=True,
    max_action_dim=32,
    llm_expert=dict(
        type='ConditionGemmaModel',
        attention_bias=False,
        adarms_cond_dim=1024,
        attention_dropout=0.0,
        bos_token_id=2,
        eos_token_id=1,
        head_dim=256,
        hidden_act='gelu_pytorch_tanh',
        hidden_activation='gelu_pytorch_tanh',
        hidden_size=1024,
        initializer_range=0.02,
        intermediate_size=4096,
        max_position_embeddings=8192,
        model_type='gemma',
        num_attention_heads=8,
        num_hidden_layers=18,
        num_key_value_heads=1,
        pad_token_id=0,
        rms_norm_eps=1e-06,
        rope_theta=10000.0,
        torch_dtype='float32',
        transformers_version='4.48.1',
        use_adarms=True,
        use_cache=True,
        vocab_size=257152),
    freeze_llm_backbone=False,
    freeze_vision_backbone=False,
    pretrained_name_or_path=  # noqa: E251
    './checkpoints/pi05_base/model.safetensors',  # noqa: E501
    name_mapping={
        'llm_backbone': 'paligemma_with_expert.paligemma.model.language_model',
        'vision_backbone.vision':
        'paligemma_with_expert.paligemma.model.vision_tower',
        'projector.projector':
        'paligemma_with_expert.paligemma.model.multi_modal_projector.linear',
        'llm_expert': 'paligemma_with_expert.gemma_expert.model',
        'time_mlp_in.projector': 'time_mlp_in',
        'time_mlp_out.projector': 'time_mlp_out',
        'action_in_proj.projector': 'action_in_proj',
        'action_out_proj.projector': 'action_out_proj',
        'llm_backbone.embed_tokens': 'paligemma_with_expert.paligemma.lm_head',
    },
    params_to_change_dtype=[
        'llm_expert.llm.model.layers',
        'vlm_backbone.vlm.model.language_model.layers',
        'vlm_backbone.vlm.model.vision_tower',
        'vlm_backbone.vlm.model.multi_modal_projector',
    ],
    ori_action_dim=7,
    # Supervise all padded model dimensions, as in OpenPI.
    loss_action_dim=32,
    # ---- LoRA（doc 03：冻结主干，只训适配器 + 动作投影层）----
    use_lora=True,
    lora_rank=32,
    lora_alpha=64,
    lora_dropout=0.0,
    lora_target_modules=[
        'q_proj', 'v_proj', 'k_proj', 'o_proj',
        'gate_proj', 'up_proj', 'down_proj',
        'projector.projector',
        'out_proj', 'fc1', 'fc2',
    ],
    modules_to_save=[
        'action_in_proj', 'action_out_proj',
        'time_mlp_in', 'time_mlp_out',
    ],
)


inference_model = model.copy()

train_dataloader = dict(
    per_device_batch_size=4,
    per_device_num_workers=4,
    dataset=dict(
        type='DistributedRepeatingDataset',
        dataset_statistics=_NUT_INSERT_STATS,
        name_mappings={
            'observation.state': ['proprio'],
            'action': ['action'],
        },
        statistic_keys=['observation.state', 'action', 'timestamp'],
        statistic_name='nut_insert',
        datasets=[
            dict(
                type='ParquetDataset',
                data_root_path=[
                    './datasets/nut_insert_lerobotv2.1_v2p',
                    './datasets/nut_insert_lerobotv2.1_v2np',
                ],
                action_key='action',
                transforms=[
                    dict(
                        type='ProcessParquetInputs',
                        parquet_keys=[
                            'observation.state', 'timestamp', 'actions',
                            'info', 'stats', 'action_masks'
                        ],
                        video_keys=[
                            'observation.images.agentview',
                            'observation.images.wrist',
                        ],
                        name_mappings={
                            'observation.state': ['states'],
                            'actions': ['actions'],
                        }),
                    dict(
                        type='NormalizeStatesAndActions',
                        action_dim=None,
                        state_dim=None,
                        state_key='proprio',
                        action_key='action',
                        norm_type='min_max',
                        zero_constant_min_max_dims=True,
                        output_dtype='float32'),
                    dict(type='PreparePromptWithState'),
                    dict(
                        type='ProcessPrompts',
                        max_len=64,
                        tokenizer=dict(
                            type='PretrainedTokenizer',
                            model_path='checkpoints/pi05_base',
                        )),
                    dict(type='PadStatesAndActions', model_action_dim=32),
                    dict(
                        type='ResizeImagesWithPad',
                        height=224,
                        width=224,
                        backend='pil'),
                    dict(type='SimpleNormalizeImages'),
                ],
                action_window_size=50,
                window_start_idx=0,
                supervise_terminal_padding=True,
                statistic_name='nut_insert'),
        ],
    ))

runner = dict(
    type='DDPTrainRunner',
    max_steps=20000,
    max_epochs=None,
    grad_accumulation_steps=2,
    save_iter_interval=2500,
    max_keep_ckpts=1,
    seed=42,
    optimizer=dict(
        type='AdamW',
        lr=5e-5,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        foreach=False,
        fused=True,
    ),
    max_grad_norm=1.0,
    collator=dict(
        type='DictCollator',
        keys=[
            'states', 'timestamp', 'images', 'img_masks',
            'lang_tokens', 'lang_masks', 'actions', 'action_masks',
        ],
        meta_keys=['task_description', 'prompt', 'info', 'stats']),
    sampler=None,
    lr_scheduler=dict(
        type='linear-warmup+cosine-decay',
        warmup_ratio=0.03),
    tokenizer=dict(
        type='PretrainedTokenizer',
        model_path='checkpoints/pi05_base',
    ),
    metric=dict(
        type='VLAMetric',
        active_trackers=('jsonl',),
        run_dir='work_dirs',
        window_size=1),
    enable_gradient_checkpointing=True,
    enable_mixed_precision_training=True,
    mixed_precision_dtype='bf16',
    static_graph=False,
    # 冻结主干 bf16 + LoRA/modules_to_save(fp32)：4090 24G 下 fp32 主干会 OOM；
    # openpi_fp32_flow 需要动作/时间投影层保持 fp32，modules_to_save 正好覆盖它们。
    keep_lora_trainable_params_fp32=True,
)
