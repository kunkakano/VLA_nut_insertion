#!/usr/bin/env python3
"""Phase0 canary: bias vs variance of flow sampling at demo frames (retimed data)."""
import json
import os
import pickle
import socket
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, '/root/vla_rl')
os.chdir('/root/FluxVLA')
sys.path.insert(0, '/root/FluxVLA')
from mmengine import Config  # noqa: E402
from fluxvla.engines import build_dataset_from_cfg  # noqa: E402
from task_env import get_step, make_env  # noqa: E402

CFG = 'configs/pi05/pi05_paligemma_nut_insert_retimed_lora.py'
cfg = Config.fromfile(CFG)
all_stats = cfg.train_dataloader.dataset.dataset_statistics
st = all_stats['nut_insert']
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])
alo = np.asarray(st['action']['min']); ahi = np.asarray(st['action']['max'])
lo_s = np.asarray(st['proprio']['min']); hi_s = np.asarray(st['proprio']['max'])

sock = socket.create_connection(('127.0.0.1', 9999))


def send(o):
    b = pickle.dumps(o, protocol=4)
    sock.sendall(struct.pack('>I', len(b)) + b)


def recv():
    h = b''
    while len(h) < 4:
        h += sock.recv(4 - len(h))
    n = struct.unpack('>I', h)[0]
    b = b''
    while len(b) < n:
        b += sock.recv(n - len(b))
    return pickle.loads(b)


send({'cmd': 'ping'}); print('ping', recv(), flush=True)
K = 8


def query(agent, wrist, state, k=1, noise_scale=1.0, noise_seed=None):
    send({'agentview': agent, 'wrist': wrist, 'state': state,
          'language': 'insert the nut onto the peg', 'k': k,
          'noise_scale': noise_scale, 'noise_seed': noise_seed})
    return np.clip(np.asarray(recv()['actions'], dtype=np.float32)[:10, :7], -1, 1)


def eval_frame(idx, tag):
    d = ds.__getitem__(idx, all_stats)
    images = np.asarray(d['images'])
    state_n = np.asarray(d['states'])[:8]
    state = lo_s + (state_n + 1.0) / 2.0 * (hi_s - lo_s)
    imgs = np.clip((images * 0.5 + 0.5) * 255.0, 0, 255).round().astype(np.uint8)
    agent = np.transpose(imgs[:3], (1, 2, 0)).copy()
    wrist = np.transpose(imgs[3:], (1, 2, 0)).copy()
    gt = np.clip(alo + (np.asarray(d['actions'])[:10, :7] + 1.0) / 2.0 * (ahi - alo), -1, 1)
    singles = [query(agent, wrist, state) for _ in range(5)]
    single_err = [np.abs(s - gt).mean() for s in singles]
    avg8 = query(agent, wrist, state, k=K)
    zero = query(agent, wrist, state, noise_scale=0.0)
    fix = query(agent, wrist, state, noise_seed=0)
    rot_err = {}
    for name, pred in [('avg8', avg8), ('zero', zero), ('fix', fix)]:
        rot_err[name] = float(np.abs(pred - gt)[:, [3, 4, 5]].mean())
    print(f'{tag} idx={idx:5d} | single MAE mean {np.mean(single_err):.4f} '
          f'std {np.std(single_err):.4f} | avg{K} {np.abs(avg8-gt).mean():.4f} '
          f'| zero {np.abs(zero-gt).mean():.4f} | fixed0 {np.abs(fix-gt).mean():.4f} '
          f'| rot: avg8 {rot_err["avg8"]:.3f} zero {rot_err["zero"]:.3f} fix {rot_err["fix"]:.3f} '
          f'| gt_mag {np.abs(gt).mean():.3f}', flush=True)
    return singles, avg8, gt


for t in [0, 60, 100, 130, 150, 162, 173, 184, 194, 250, 300, 400, 500, 564, 600]:
    eval_frame(t, 'ep0')

# eval-rendered initial frame for trial 1 (seed 1 == demo ep1 initial placement)
env = make_env(horizon=300)
np.random.seed(1); obs = env.reset(); rec = get_step(env, obs)
d0 = ds.__getitem__(0, all_stats)
gt0 = np.clip(alo + (np.asarray(d0['actions'])[:10, :7] + 1.0) / 2.0 * (ahi - alo), -1, 1)
singles = [query(rec['agentview'], rec['wrist'], rec['state']) for _ in range(5)]
avg8 = query(rec['agentview'], rec['wrist'], rec['state'], k=K)
zero = query(rec['agentview'], rec['wrist'], rec['state'], noise_scale=0.0)
fix = query(rec['agentview'], rec['wrist'], rec['state'], noise_seed=0)
print(f'eval-render seed1 init | single MAE {np.mean([np.abs(s-gt0).mean() for s in singles]):.4f} '
      f'| avg{K} {np.abs(avg8-gt0).mean():.4f} | zero {np.abs(zero-gt0).mean():.4f} '
      f'| fixed0 {np.abs(fix-gt0).mean():.4f}', flush=True)
env.close(); sock.close()
