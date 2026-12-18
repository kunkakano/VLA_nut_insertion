#!/usr/bin/env python3
"""Rigorous check: training dataset sample images/actions vs raw video/parquet."""
import os, sys
import numpy as np
import torch
from mmengine import Config
os.chdir('/root/FluxVLA'); sys.path.insert(0, '/root/FluxVLA')
from fluxvla.engines import build_dataset_from_cfg

cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
ds_cfg = cfg.train_dataloader.dataset.datasets[0]
stats = cfg.train_dataloader.dataset.dataset_statistics['nut_insert']
ds = build_dataset_from_cfg(ds_cfg)
L = len(ds)
for idx in [105474, 70316, 0]:
    d = ds.__getitem__(idx, cfg.train_dataloader.dataset.dataset_statistics)
    row = ds.dataset[idx]
    ep = int(row['episode_index']); fi = int(row['frame_index'])
    # raw video frames (decode directly)
    import cv2
    out = {}
    for key, cam in [('observation.images.agentview', 'agentview'),
                     ('observation.images.wrist', 'wrist')]:
        path = f'datasets/nut_insert_lerobotv2.1/videos/chunk-000/{key}/episode_{ep:06d}.mp4'
        cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, im = cap.read(); cap.release()
        out[cam] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    # training sample images: (6,224,224) normalized [-1,1]
    imgs = np.asarray(d['images'])  # (6,H,W)
    rec = ((imgs * 0.5 + 0.5) * 255.0).round().clip(0, 255).astype(np.uint8)
    rec_agent = np.transpose(rec[:3], (1, 2, 0))
    rec_wrist = np.transpose(rec[3:], (1, 2, 0))
    da = int(np.abs(rec_agent.astype(int) - out['agentview'].astype(int)).max())
    dw = int(np.abs(rec_wrist.astype(int) - out['wrist'].astype(int)).max())
    # action window: sample normalized actions vs parquet raw actions
    actions = np.asarray(d['actions'])  # (50,32)
    raw_win = np.stack([np.asarray(ds.dataset[idx + k]['action'])
                        for k in range(10)])
    lo = np.asarray(stats['action']['min']); hi = np.asarray(stats['action']['max'])
    span = hi - lo
    exp = np.where(span != 0, (raw_win - lo) / np.where(span != 0, span + 1e-6, 1.0) * 2 - 1, 0.0)
    act_diff = float(np.abs(actions[:10, :7] - exp).max())
    # state
    state = np.asarray(d['states'])[:8]
    lo_s = np.asarray(stats['proprio']['min']); hi_s = np.asarray(stats['proprio']['max'])
    span_s = hi_s - lo_s
    raw_state = np.asarray(row['observation.state'])
    exp_s = np.where(span_s != 0, (raw_state - lo_s) / np.where(span_s != 0, span_s + 1e-6, 1.0) * 2 - 1, 0.0)
    st_diff = float(np.abs(state - exp_s).max())
    print(f'idx {idx} ep {ep} f {fi}: image maxdiff agentview {da} wrist {dw}; '
          f'action window diff {act_diff:.2e}; state diff {st_diff:.2e}; '
          f'action[:, :7] range [{actions[:10,:7].min():.2f},{actions[:10,:7].max():.2f}]')
