import os, sys, numpy as np
os.chdir('/root/FluxVLA'); sys.path.insert(0,'/root/FluxVLA')
from mmengine import Config
from fluxvla.engines import build_dataset_from_cfg
cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
all_stats = cfg.train_dataloader.dataset.dataset_statistics; st = all_stats['nut_insert']
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])
alo=np.asarray(st['action']['min']); ahi=np.asarray(st['action']['max'])
for t in [0, 163]:
    d = ds.__getitem__(t, all_stats)
    g1 = np.clip(alo + (np.asarray(d['actions'])[:10,:7]+1)/2*(ahi-alo), -1, 1)
    raw = np.stack([np.asarray(ds.dataset[t+k]['action'], dtype=np.float32) for k in range(10)])
    g2 = np.clip(alo + ((raw+1)/2)*(ahi-alo), -1, 1)
    print('t',t,'gt1(pos0)', np.round(g1[0],3), 'gt2(pos0)', np.round(g2[0],3), 'maxdiff', float(np.abs(g1-g2).max()))
    print('  gt1 rot dims mean abs', np.round(np.abs(g1[:,3:6]).mean(0),3), 'gt2', np.round(np.abs(g2[:,3:6]).mean(0),3))
    print('  raw parquet action[0]', np.round(ds.dataset[t]['action'],3))
    print('  norm action[0]', np.round(np.asarray(d['actions'])[0,:7],3))
