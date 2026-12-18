import sys, time
import numpy as np, torch
from omegaconf import OmegaConf
sys.path.insert(0, '/root/vla_rl')
from nut_insert_env import NutInsertEnv
cfg = OmegaConf.create(dict(
    seed=0, auto_reset=True, ignore_terminations=True, is_eval=True,
    group_size=1, use_fixed_reset_state_ids=True,
    use_ordered_reset_state_ids=True, max_episode_steps=15,
    reward_weights=dict(dist=1.0, lift=2.0, success=5.0, contact=0.0,
                        near_radius=0.10),
    perturbation=dict(enabled=False), video_cfg=dict(save_video=False)))
env = NutInsertEnv(cfg, num_envs=2, seed_offset=0, total_num_processes=1,
                   worker_info=None)
obs, _ = env.reset()
print('reset ids', env.reset_state_ids)
rng = np.random.default_rng(0)
acts = rng.uniform(-0.2, 0.2, (2, 10, 7)).astype(np.float32)
obs_list, r, term, trunc, infos = env.chunk_step(acts)
print('step1: rewards', tuple(r.shape), 'term', term.tolist(), 'trunc', trunc.tolist())
print('last infos keys', list(infos[-1].keys()))
if 'final_info' in infos[-1]:
    print('final_info episode keys', list(infos[-1]['final_info']['episode'].keys()))
print('obs last shapes', {k: tuple(v.shape) if hasattr(v,'shape') else v for k,v in obs_list[-1].items()})
obs_list2, r2, term2, trunc2, infos2 = env.chunk_step(acts)
print('step2: trunc', trunc2.tolist(), 'new reset ids', env.reset_state_ids)
print('infos2 keys', list(infos2[-1].keys()))
if 'final_info' in infos2[-1]:
    print('final_info ep keys', list(infos2[-1]['final_info']['episode'].keys()))
    print('final success', infos2[-1]['final_info']['episode']['success_once'].tolist())
env.close()
