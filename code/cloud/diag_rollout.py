#!/usr/bin/env python3
"""Closed-loop rollout diagnostic: compare policy rollout vs demo (episode 1) states."""
import json
import os
import pickle
import socket
import struct
import sys

import numpy as np

os.environ['MUJOCO_GL'] = 'egl'
sys.path.insert(0, '/root/vla_rl')
os.chdir('/root/FluxVLA')
sys.path.insert(0, '/root/FluxVLA')
from mmengine import Config  # noqa: E402
from fluxvla.engines import build_dataset_from_cfg  # noqa: E402
from task_env import LANGUAGE, get_step, make_env  # noqa: E402

cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
stats = cfg.train_dataloader.dataset.dataset_statistics['nut_insert']
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])
demo_states = np.stack([np.asarray(ds.dataset[i]['observation.state'], dtype=np.float32)
                        for i in range(785)])
demo_actions = np.stack([np.asarray(ds.dataset[i]['action'], dtype=np.float32)
                         for i in range(785)])
nut_id = None
env = make_env(horizon=2000)
nut_id = env.sim.model.body_name2id('RoundNut_main')
np.random.seed(1)
obs = env.reset()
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
recv()
chunk = None
ci = 0
first_grip_close = None
log = []
for t in range(400):
    if chunk is None or ci >= 10:
        rec = get_step(env, obs)
        send({'agentview': rec['agentview'], 'wrist': rec['wrist'],
              'state': rec['state'], 'language': LANGUAGE})
        chunk = np.clip(np.asarray(recv()['actions'], dtype=np.float32), -1, 1)
        ci = 0
    action = chunk[ci]
    ci += 1
    if first_grip_close is None and action[6] > 0.5:
        first_grip_close = t
    obs, _, _, _ = env.step(action)
    st = np.asarray(demo_states[t]) if t < len(demo_states) else None
    cur = get_step(env, obs)['state'] if t % 10 == 9 else None
    nut = env.sim.data.body_xpos[nut_id].copy()
    log.append({'t': t, 'nut': [float(x) for x in nut], 'act': [float(x) for x in action]})
    if t % 20 == 0 and st is not None:
        rec = get_step(env, obs)
        d = np.abs(rec['state'][:7] - st[:7]).max()
        g = rec['state'][7]
        print(f't={t:3d} max|dq|={d:.3f} pol_grip_width={g:.3f} nut_z={nut[2]:.3f} '
              f'nut_xy=({nut[0]:.3f},{nut[1]:.3f}) demo_action_grip={demo_actions[t][6]:+.0f}', flush=True)
print('first policy gripper-close step (act[6]>0.5):', first_grip_close,
      '| demo close onset:', int(np.argmax(demo_actions[:, 6] > 0.5)))
env.close()
sock.close()
np.save('/root/vla_eval/diag/rollout_log.npy', np.array(log, dtype=object), allow_pickle=True)
