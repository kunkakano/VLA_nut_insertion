# Copyright 2026 Limx Dynamics / (project-specific config)
#
# 本任务：带随机扰动的精准插入（robosuite NutAssemblyRound，螺母套柱）
# v2 混合数据：clean 300(81653 帧) + 噪声注入 600(140611) + recovery 400(103265) = 325529 帧，10Hz；stats=契约⑤v2；从 il_v2 step-20000 adapter 续训 20k（~0.49 epoch 混合数据）
# π0.5 (pi05_base) + LoRA 微调配置。
#
# 来源：configs/pi05/pi05_paligemma_ur3_full_finetune.py 的 pi05_base 配方
#   - 状态离散进 prompt（PreparePromptWithState），图像 [-1, 1]（SimpleNormalizeImages）
#   - tokenizer = checkpoints/pi05_base（PretrainedTokenizer），max_len=64（本任务 prompt 仅 44~47 token）
#   - 动作 H=50（pi05_base 的 action_horizon），ori_action_dim=7，loss 32 维
# 差异：
#   - 数据集 = ./datasets/nut_insert_lerobotv2.1_v2,./datasets/nut_insert_lerobotv2.1_v2n,./datasets/nut_insert_lerobotv2.1_recovery（FluxVLA 视频版 LeRobot v2.1）
#   - 归一化 = 契约 ⑤ 固定的 min/max（min_max；状态离散进 prompt 需要落在 [-1,1]，
#     mean/std 会让约三分之一的状态值被 digitize 截断；动作 3/4 维恒 0 由 zero_constant_min_max_dims 处理），不重算
#   - LoRA：rank 32 / alpha 64 / 冻结主干 + 训练动作投影层
#   - 单卡 4090：DDPTrainRunner、bs 4×累积 2（等效 8）、梯度检查点、bf16 冻结主干 +
#     fp32 LoRA/动作投影层（openpi_fp32_flow）
import json

# 契约 ⑤ 统计量（来自 data/stats/norm_stats.json，原样嵌入；不要在这里重算）
_NUT_INSERT_STATS = {'nut_insert': {'proprio': {'mean': [-0.15613430091700167,
                                     0.5708452628458327,
                                     -0.12977029797463197,
                                     -2.228258038341861,
                                     0.2047491960370523,
                                     2.8094011237613628,
                                     0.5399299382198629,
                                     0.04855094377413667],
                            'std': [0.20830290067119395,
                                    0.22649166001439708,
                                    0.1880994893681675,
                                    0.41478319080883674,
                                    0.3855372424383523,
                                    0.31082055305250017,
                                    1.4662402200426907,
                                    0.023266590061159637],
                            'min': [-1.1010849475860596,
                                    0.1447458267211914,
                                    -0.7404529452323914,
                                    -2.8076770305633545,
                                    -0.8916007876396179,
                                    1.6447384357452393,
                                    -2.182091236114502,
                                    0.030025485903024673],
                            'max': [0.5256669521331787,
                                    1.5476758480072021,
                                    0.5473397970199585,
                                    -0.220720574259758,
                                    2.04242205619812,
                                    3.4891598224639893,
                                    2.8041679859161377,
                                    0.07999951392412186]},
                'action': {'mean': [0.056467291172292204,
                                    -0.017462567379062696,
                                    0.0011112174203125355,
                                    0.0,
                                    0.0,
                                    -0.001127965277399104,
                                    0.2402973558840459],
                           'std': [0.12350360664207127,
                                   0.10109486845555103,
                                   0.1005281476023606,
                                   0.0,
                                   0.0,
                                   0.13969205307571841,
                                   0.9706993256179466],
                           'min': [-0.3247901499271393,
                                   -0.9698392748832703,
                                   -0.3327997326850891,
                                   0.0,
                                   0.0,
                                   -1.0,
                                   -1.0],
                           'max': [0.4000000059604645,
                                   0.3399604260921478,
                                   0.4515884220600128,
                                   0.0,
                                   0.0,
                                   1.0,
                                   1.0]},
                '__source__': '<project>/data/stats_v2/norm_stats.json (contract #5)'}}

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
                    './datasets/nut_insert_lerobotv2.1_v2',
                    './datasets/nut_insert_lerobotv2.1_v2n',
                    './datasets/nut_insert_lerobotv2.1_recovery',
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
