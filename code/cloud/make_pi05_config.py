#!/usr/bin/env python3
"""生成本任务的 π0.5 LoRA 微调配置（基于 FluxVLA 的 UR3 pi05_base 配方）。

输入:  ../data/stats/norm_stats.json（契约 ⑤，一次算好，原样嵌入）
输出:  pi05_paligemma_nut_insert_lora.py
"""
import argparse
import json
import pprint
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--stats', default='<project>/data/stats/norm_stats.json')
ap.add_argument('--dataset', default='./datasets/nut_insert_lerobotv2.1')
ap.add_argument('--out', default='<project>/cloud/pi05_paligemma_nut_insert_lora.py')
ap.add_argument('--max-steps', type=int, default=20000)
ap.add_argument('--note', default='')
args = ap.parse_args()

ROOT = Path('<FluxVLA>')
UR3 = ROOT / 'configs/pi05/pi05_paligemma_ur3_full_finetune.py'
OUT = Path(args.out)
STATS = Path(args.stats)

# ---------- 1. 取 UR3 的 model 配置块（pi05_base 配方）----------
src = UR3.read_text(encoding='utf-8')
start = src.index('model = dict(')
end = src.index('inference_model = model.copy()')
model_block = src[start:end].rstrip()

lora_block = '''    # ---- LoRA（doc 03：冻结主干，只训适配器 + 动作投影层）----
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
'''
anchor = '    loss_action_dim=32,\n)'
assert anchor in model_block
model_block = model_block.replace(
    anchor, '    loss_action_dim=32,\n' + lora_block + ')')

# ---------- 2. 契约 ⑤ 统计量（原样嵌入，不重算）----------
d = json.loads(STATS.read_text())
state = {k: d['state'][k] for k in ('mean', 'std', 'min', 'max')}
action = {k: d['action'][k] for k in ('mean', 'std', 'min', 'max')}
stats = {
    'nut_insert': {
        'proprio': state,
        'action': action,
        '__source__': (str(args.stats) + ' (contract #5)'),
    }
}
stats_literal = pprint.pformat(stats, width=100, sort_dicts=False)

header = '''# Copyright 2026 Limx Dynamics / (project-specific config)
#
# 本任务：带随机扰动的精准插入（robosuite NutAssemblyRound，螺母套柱）
# π0.5 (pi05_base) + LoRA 微调配置。
#
# 来源：configs/pi05/pi05_paligemma_ur3_full_finetune.py 的 pi05_base 配方
#   - 状态离散进 prompt（PreparePromptWithState），图像 [-1, 1]（SimpleNormalizeImages）
#   - tokenizer = checkpoints/pi05_base（PretrainedTokenizer），max_len=64（本任务 prompt 仅 44~47 token）
#   - 动作 H=50（pi05_base 的 action_horizon），ori_action_dim=7，loss 32 维
# 差异：
#   - 数据集 = ./datasets/nut_insert_lerobotv2.1（FluxVLA 视频版 LeRobot v2.1）
#   - 归一化 = 契约 ⑤ 固定的 min/max（min_max；状态离散进 prompt 需要落在 [-1,1]，
#     mean/std 会让约三分之一的状态值被 digitize 截断；动作 3/4 维恒 0 由 zero_constant_min_max_dims 处理），不重算
#   - LoRA：rank 32 / alpha 64 / 冻结主干 + 训练动作投影层
#   - 单卡 4090：DDPTrainRunner、bs 4×累积 2（等效 8）、梯度检查点、bf16 冻结主干 +
#     fp32 LoRA/动作投影层（openpi_fp32_flow）
import json

# 契约 ⑤ 统计量（来自 data/stats/norm_stats.json，原样嵌入；不要在这里重算）
_NUT_INSERT_STATS = %s

''' % stats_literal

dataloader = '''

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
                    './datasets/nut_insert_lerobotv2.1',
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
'''

roots = [r.strip() for r in args.dataset.split(',') if r.strip()]
base_line = "                data_root_path=[\n                    './datasets/nut_insert_lerobotv2.1',\n                ],"
roots_block = "                data_root_path=[\n" + ''.join(
    "                    '%s',\n" % r for r in roots) + "                ],"
dataloader = dataloader.replace(base_line, roots_block)
header = header.replace('./datasets/nut_insert_lerobotv2.1', args.dataset)
text = header + model_block + '\n' + dataloader
text = text.replace('max_steps=20000,', 'max_steps=%d,' % args.max_steps)
if args.note:
    text = text.replace('# 本任务：带随机扰动的精准插入（robosuite NutAssemblyRound，螺母套柱）',
                        '# 本任务：带随机扰动的精准插入（robosuite NutAssemblyRound，螺母套柱）\n# ' + args.note)
OUT.write_text(text, encoding='utf-8')
print('wrote', OUT, OUT.stat().st_size, 'bytes')
