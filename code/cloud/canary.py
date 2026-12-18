#!/usr/bin/env python3
"""Canary: feed training frames to the policy server, compare predicted vs demo actions."""
import os
import pickle
import socket
import struct
import sys

import numpy as np

os.chdir('/root/FluxVLA')
sys.path.insert(0, '/root/FluxVLA')
from mmengine import Config  # noqa: E402
from fluxvla.engines import build_dataset_from_cfg  # noqa: E402

cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
all_stats = cfg.train_dataloader.dataset.dataset_statistics
stats = all_stats['nut_insert']
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])

sock = socket.create_connection(('127.0.0.1', 9999))


def send(obj):
    data = pickle.dumps(obj, protocol=4)
    sock.sendall(struct.pack('>I', len(data)) + data)


def recv():
    hdr = b''
    while len(hdr) < 4:
        hdr += sock.recv(4 - len(hdr))
    n = struct.unpack('>I', hdr)[0]
    data = b''
    while len(data) < n:
        data += sock.recv(n - len(data))
    return pickle.loads(data)


send({'cmd': 'ping'})
print('ping', recv())
lo = np.asarray(stats['proprio']['min'])
hi = np.asarray(stats['proprio']['max'])
alo = np.asarray(stats['action']['min'])
ahi = np.asarray(stats['action']['max'])
frames = [0, 100, 150, 158, 163, 170, 200, 250, 300, 400, 500, 600, 700]
for f in frames:
    d = ds.__getitem__(f, all_stats)
    images = np.asarray(d['images'])
    state_n = np.asarray(d['states'])[:8]
    state = lo + (state_n + 1.0) / 2.0 * (hi - lo)
    imgs = np.clip((images * 0.5 + 0.5) * 255.0, 0, 255).round().astype(np.uint8)
    agent = np.transpose(imgs[:3], (1, 2, 0)).copy()
    wrist = np.transpose(imgs[3:], (1, 2, 0)).copy()
    send({'agentview': agent, 'wrist': wrist,
          'state': state.astype(np.float32),
          'language': 'insert the nut onto the peg'})
    resp = recv()
    pred = np.clip(np.asarray(resp['actions'])[:10, :7], -1, 1)
    gt_n = np.asarray(d['actions'])[:10, :7]
    gt = np.clip(alo + (gt_n + 1.0) / 2.0 * (ahi - alo), -1, 1)
    mae = np.abs(pred - gt).mean(axis=0)
    print(f'f={f:3d} MAE pos {mae[:3].mean():.3f} rot {mae[3:6].mean():.3f} '
          f'grip {mae[6]:.3f} | pred_grip {pred[0, 6]:+.2f} gt_grip {gt[0, 6]:+.2f} '
          f'| pred_pos0 {np.round(pred[0, :3], 2)} gt_pos0 {np.round(gt[0, :3], 2)}')
sock.close()
