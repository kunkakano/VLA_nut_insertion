import os, sys, numpy as np
sys.path.insert(0,'/root/vla_rl'); os.chdir('/root/FluxVLA'); sys.path.insert(0,'/root/FluxVLA'); os.environ['MUJOCO_GL']='egl'
from mmengine import Config
from fluxvla.engines import build_dataset_from_cfg
cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
all_stats = cfg.train_dataloader.dataset.dataset_statistics
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])
d = ds.__getitem__(0, all_stats)
imgs = np.asarray(d['images'])
tr_agent = np.transpose(np.clip((imgs[:3]*0.5+0.5)*255,0,255).round().astype(np.uint8),(1,2,0))
tr_wrist = np.transpose(np.clip((imgs[3:]*0.5+0.5)*255,0,255).round().astype(np.uint8),(1,2,0))
from task_env import make_env, get_step
env = make_env(horizon=500)
np.random.seed(1); obs = env.reset(); rec = get_step(env, obs)
for name, a, b in [('agent', tr_agent, rec['agentview']), ('wrist', tr_wrist, rec['wrist'])]:
    d_ = np.abs(a.astype(int)-b.astype(int))
    print(name, 'mean_abs', round(float(d_.mean()),3), 'max', int(d_.max()), 'p99', int(np.percentile(d_,99)))
    print('  means train/eval', round(float(a.mean()),2), round(float(b.mean()),2))
    # try other orientation for sanity
    for tag, v in [('flipUD', b[::-1]), ('flipLR', b[:, ::-1])]:
        print('   ', tag, 'mean', round(float(np.abs(a.astype(int)-v.astype(int)).mean()),3))
env.close()
