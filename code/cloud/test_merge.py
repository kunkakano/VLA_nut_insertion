#!/usr/bin/env python3
"""CPU check: merge(pi05_base, step-2500 adapter) == step-2500 merged .pt."""
import os, sys, time
import torch
os.chdir('/root/FluxVLA'); sys.path.insert(0, '/root/FluxVLA')
from mmengine import Config
from fluxvla.engines import build_vla_from_cfg
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
t0 = time.time()
cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
model = build_vla_from_cfg(cfg.model.copy())
model.freeze_backbones()
model.from_pretrained()
print('base loaded', round(time.time() - t0, 1), 's', flush=True)
lora_cfg = LoraConfig(r=int(cfg.model.lora_rank),
                      lora_alpha=int(cfg.model.lora_alpha),
                      lora_dropout=float(cfg.model.lora_dropout),
                      target_modules=list(cfg.model.lora_target_modules),
                      modules_to_save=list(cfg.model.modules_to_save),
                      init_lora_weights='gaussian')
pm = get_peft_model(model, lora_cfg)
ad = '/root/FluxVLA/work_dirs/il_baseline/adapters/step-002500'
res = set_peft_model_state_dict(pm, load_file(os.path.join(ad, 'adapter_model.safetensors')))
print('adapter loaded: missing', len(res.missing_keys), 'unexpected', len(res.unexpected_keys))
merged = pm.merge_and_unload()
sd_merge = merged.state_dict()
ck = torch.load('/root/FluxVLA/work_dirs/il_baseline/checkpoints/step-002500-epoch-000-loss=0.0076.pt',
                map_location='cpu', mmap=True, weights_only=True)
sd_ckpt = ck['model']
print('keys equal:', set(sd_merge) == set(sd_ckpt), 'n', len(sd_merge))
names = [k for k in sd_merge if 'q_proj.weight' in k][:1] + \
        [k for k in sd_merge if 'action_in_proj' in k][:1] + \
        [k for k in sd_merge if 'time_mlp_in' in k][:1] + \
        [k for k in sd_merge if 'vision_backbone' in k and '.weight' in k][:1]
for n in names:
    a = sd_merge[n].float(); b = sd_ckpt[n].float()
    print(n, 'shape', tuple(a.shape), 'max_abs_diff', float((a - b).abs().max()))
print('total', round(time.time() - t0, 1), 's')
