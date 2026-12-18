#!/usr/bin/env python3
"""Phase0: teacher-forced prefix (K steps of demo actions) then policy, retimed data.
Evaluates whether the *initial action error* is the bottleneck: trials 1..4 correspond to
demo episodes 1..4 (same initial placements); GT actions from the retimed dataset."""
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
from task_env import LANGUAGE, get_step, make_env  # noqa: E402

DATA = '/root/FluxVLA/datasets/nut_insert_lerobotv2.1_retimed'
eps = [json.loads(l) for l in open(os.path.join(DATA, 'meta/episodes.jsonl'))]
lengths = [e['length'] for e in sorted(eps, key=lambda e: e['episode_index'])]
starts = np.cumsum([0] + lengths)
import pyarrow.parquet as pq  # noqa: E402
# raw actions per episode directly from parquet files
ep_actions = {}
for i in range(5):
    t = pq.read_table(os.path.join(DATA, f'data/chunk-000/episode_{i:06d}.parquet'),
                      columns=['action', 'observation.state'])
    ep_actions[i] = np.asarray([np.asarray(a, dtype=np.float32) for a in t['action'].to_pylist()])

env = make_env(horizon=2500)
nut_id = env.sim.model.body_name2id('RoundNut_main')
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
for K in [0, 10, 50]:
    for trial in [1, 2, 3, 4]:
        ep = trial - 1
        acts = ep_actions[ep]
        np.random.seed(trial)
        obs = env.reset()
        chunk = None; ci = 10; hold = 0; success_step = None
        for t in range(1500):
            if t < K:
                act = acts[t]
            else:
                if chunk is None or ci >= 10:
                    rec = get_step(env, obs)
                    send({'agentview': rec['agentview'], 'wrist': rec['wrist'],
                          'state': rec['state'], 'language': LANGUAGE,
                          'k': 1, 'noise_scale': 1.0, 'noise_seed': None})
                    chunk = np.clip(np.asarray(recv()['actions'], dtype=np.float32), -1, 1)
                    ci = 0
                act = chunk[ci]; ci += 1
            obs, _, _, _ = env.step(act)
            if env._check_success():
                hold += 1
            else:
                hold = 0
            if hold >= 10:
                success_step = t
                break
        print(f'K={K:3d} trial={trial} success_step={success_step}', flush=True)
env.close(); sock.close()
