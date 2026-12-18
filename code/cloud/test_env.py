#!/usr/bin/env python3
"""Smoke test for the RLinf NutAssemblyRound env (CPU / OSMesa, no GPU)."""
import os
import sys
import time

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, '/root/vla_rl')
from nut_insert_env import NutInsertEnv


cfg = OmegaConf.create(dict(
    seed=0, auto_reset=False, ignore_terminations=True, is_eval=False,
    group_size=1, use_fixed_reset_state_ids=False,
    use_ordered_reset_state_ids=False, max_episode_steps=30,
    reward_weights=dict(dist=1.0, lift=2.0, success=5.0, contact=0.0,
                        near_radius=0.10),
    perturbation=dict(enabled=True, prob=1.0, kinds=['shift'],
                      levels=['light'], trigger_z=0.95),
    video_cfg=dict(save_video=False)))
t0 = time.time()
env = NutInsertEnv(cfg, num_envs=1, seed_offset=0, total_num_processes=1,
                   worker_info=None)
print('build envs:', round(time.time() - t0, 1), 's')
obs, info = env.reset()
print('reset obs:', {k: (tuple(v.shape) if hasattr(v, 'shape') else v)
                     for k, v in obs.items()})
print('obs image dtype', obs['main_images'].dtype,
      'state', obs['states'])
rng = np.random.default_rng(0)
t0 = time.time()
for t in range(5):
    obs, rew, term, trunc, infos = env.step(
        rng.uniform(-0.2, 0.2, (1, 7)).astype(np.float32))
    print(f'step {t}: reward {rew.item():.3f} term {term.item()} '
          f'trunc {trunc.item()} success {infos["episode"]["success_once"].item()} '
          f'ep_len {infos["episode"]["episode_len"].item()}')
print('5 steps:', round(time.time() - t0, 2), 's (OSMesa)')

# chunk_step with a fresh env
cfg2 = OmegaConf.create(OmegaConf.to_container(cfg))
cfg2.ignore_terminations = False
cfg2.perturbation.enabled = False
env2 = NutInsertEnv(cfg2, num_envs=2, seed_offset=1, total_num_processes=1,
                    worker_info=None)
o, _ = env2.reset()
acts = rng.uniform(-0.2, 0.2, (2, 10, 7)).astype(np.float32)
t0 = time.time()
out = env2.chunk_step(acts)
obs_list, chunk_r, chunk_term, chunk_trunc, infos_list = out
print('chunk_step:', len(obs_list), tuple(chunk_r.shape),
      tuple(chunk_term.shape), tuple(chunk_trunc.shape),
      'time', round(time.time() - t0, 2))
print('infos keys:', infos_list[-1].keys())
env.close(); env2.close()
