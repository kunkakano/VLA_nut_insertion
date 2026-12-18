#!/usr/bin/env python3
"""canary on v2 clean data: teacher-forced MAE (first-10 actions, raw action space) for the currently served model."""
import json, os, pickle, socket, struct, sys
import numpy as np

sys.path.insert(0, '/root/vla_rl'); os.chdir('/root/FluxVLA'); sys.path.insert(0, '/root/FluxVLA')
from mmengine import Config
from fluxvla.engines import build_dataset_from_cfg

CFG = 'configs/pi05/pi05_paligemma_nut_insert_v2_lora.py'
cfg = Config.fromfile(CFG)
all_stats = cfg.train_dataloader.dataset.dataset_statistics
st = all_stats['nut_insert']
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])
alo = np.asarray(st['action']['min']); ahi = np.asarray(st['action']['max'])
lo_s = np.asarray(st['proprio']['min']); hi_s = np.asarray(st['proprio']['max'])

sock = socket.create_connection(('127.0.0.1', 9999))

def send(o):
    b = pickle.dumps(o, protocol=4); sock.sendall(struct.pack('>I', len(b)) + b)

def recv():
    h = b''
    while len(h) < 4: h += sock.recv(4 - len(h))
    n = struct.unpack('>I', h)[0]; b = b''
    while len(b) < n: b += sock.recv(n - len(b))
    return pickle.loads(b)

send({'cmd': 'ping'}); print('ping', recv(), flush=True)

def query(agent, wrist, state):
    send({'agentview': agent, 'wrist': wrist, 'state': state,
          'language': 'insert the nut onto the peg', 'k': 1,
          'noise_scale': 1.0, 'noise_seed': None})
    return np.clip(np.asarray(recv()['actions'], dtype=np.float32)[:10, :7], -1, 1)

eps = [json.loads(l) for l in open('/root/FluxVLA/datasets/nut_insert_lerobotv2.1_v2/meta/episodes.jsonl')]
starts = []; acc = 0
for e in eps:
    starts.append(acc); acc += e['length']

offs = [0, 30, 60, 90, 95, 110, 150, 175]
rows = []
for ep in [0, 1, 2, 5]:
    L = eps[ep]['length']; base = starts[ep]
    for off in offs:
        if off > L - 12: continue
        idx = base + off
        d = ds.__getitem__(idx, all_stats)
        images = np.asarray(d['images']); state_n = np.asarray(d['states'])[:8]
        state = lo_s + (state_n + 1.0) / 2.0 * (hi_s - lo_s)
        imgs = np.clip((images * 0.5 + 0.5) * 255.0, 0, 255).round().astype(np.uint8)
        agent = np.transpose(imgs[:3], (1, 2, 0)).copy(); wrist = np.transpose(imgs[3:], (1, 2, 0)).copy()
        gt = np.clip(alo + (np.asarray(d['actions'])[:10, :7] + 1.0) / 2.0 * (ahi - alo), -1, 1)
        pred = query(agent, wrist, state)
        mae = float(np.abs(pred - gt).mean())
        rows.append({'ep': ep, 'off': off, 'idx': idx, 'mae': mae})
        print(f'ep{ep} off={off:3d} idx={idx:6d} MAE {mae:.4f}', flush=True)
maes = np.array([r['mae'] for r in rows])
print('SUMMARY mean MAE %.4f median %.4f n %d' % (maes.mean(), np.median(maes), len(rows)), flush=True)
for name, cond in [('early(off<=60)', lambda o: o <= 60), ('close(90-110)', lambda o: 90 <= o <= 110), ('late(>=150)', lambda o: o >= 150)]:
    v = np.array([r['mae'] for r in rows if cond(r['off'])])
    print(f'{name}: mean {v.mean():.4f} n {len(v)}', flush=True)
sock.close()
