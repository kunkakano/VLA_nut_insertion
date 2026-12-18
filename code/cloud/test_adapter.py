#!/usr/bin/env python3
"""Parity check: NutInsertRLAdapter vs the SFT interface (pi05_interface)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, '/root/vla_probe')
os.chdir('/root/FluxVLA')
sys.path.insert(0, '/root/FluxVLA')

import fluxvla.datasets.adapters  # noqa: F401  (register NutInsertRLAdapter)
from fluxvla.engines import build_processor_from_cfg  # noqa: E402
import pi05_interface as itf  # noqa: E402

sample = np.load('/root/vla_probe/sample_obs.npz')
adapter = build_processor_from_cfg(dict(
    type='NutInsertRLAdapter',
    config_path='/root/FluxVLA/configs/pi05/pi05_paligemma_nut_insert_lora.py',
    tokenizer_path='checkpoints/pi05_base',
    max_len=64))
env_obs = {
    'main_images': torch.from_numpy(sample['agentview_t0'])[None],
    'wrist_images': torch.from_numpy(sample['wrist_t0'])[None],
    'states': torch.from_numpy(sample['state_t0'].astype(np.float32))[None],
    'task_descriptions': [str(sample['language'])],
}
out = adapter(env_obs)
print('adapter outputs:', {k: tuple(v.shape) for k, v in out.items()})

stats = itf.load_stats('/root/vla_probe/norm_stats.json')
from fluxvla.engines import build_tokenizer_from_cfg
tok = build_tokenizer_from_cfg(dict(type='PretrainedTokenizer',
                                    model_path='checkpoints/pi05_base'))
inp, prompt = itf.build_inputs(sample, stats, tok, 'cpu', torch.float32)
print('images allclose:', torch.allclose(out['images'], inp['images'], atol=1e-6),
      'max diff', float((out['images'] - inp['images']).abs().max()))
print('states allclose:', torch.allclose(out['states'], inp['states'], atol=1e-6),
      'max diff', float((out['states'] - inp['states']).abs().max()))
print('tokens equal:', torch.equal(out['lang_tokens'], inp['lang_tokens']),
      'masks equal:', torch.equal(out['lang_masks'], inp['lang_masks']))
# env_actions vs itf.denormalize
rng = np.random.default_rng(0)
raw = torch.from_numpy(rng.normal(0, 0.5, (2, 10, 32)).astype(np.float32))
acts = adapter.env_actions(raw, 10, 7)
expected = itf.denormalize(raw[0, :, :7].numpy(),
                           stats['action']['min'], stats['action']['max'])
expected = np.clip(expected, -1, 1)
print('env_actions allclose:', np.allclose(acts[0].numpy(), expected, atol=1e-6),
      'shape', tuple(acts.shape))
