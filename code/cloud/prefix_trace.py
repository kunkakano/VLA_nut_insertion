import os, sys, socket, pickle, struct
import numpy as np
sys.path.insert(0,'/root/vla_rl'); os.chdir('/root/FluxVLA'); sys.path.insert(0,'/root/FluxVLA'); os.environ['MUJOCO_GL']='egl'
from mmengine import Config
from fluxvla.engines import build_dataset_from_cfg
cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
all_stats = cfg.train_dataloader.dataset.dataset_statistics; st = all_stats['nut_insert']
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])
demo_actions = np.stack([np.asarray(ds.dataset[t]['action'], dtype=np.float32) for t in range(785)])
demo_states = np.stack([np.asarray(ds.dataset[t]['observation.state'], dtype=np.float32) for t in range(785)])
alo=np.asarray(st['action']['min']); ahi=np.asarray(st['action']['max'])
from task_env import make_env, get_step, LANGUAGE
env = make_env(horizon=2500)
nut_id = env.sim.model.body_name2id('RoundNut_main')
sock = socket.create_connection(('127.0.0.1',9999))
def send(o):
    b=pickle.dumps(o,protocol=4); sock.sendall(struct.pack('>I',len(b))+b)
def recv():
    h=b''
    while len(h)<4: h+=sock.recv(4-len(h))
    n=struct.unpack('>I',h)[0]; b=b''
    while len(b)<n: b+=sock.recv(n-len(b))
    return pickle.loads(b)
send({'cmd':'ping'}); recv()
np.random.seed(1); obs = env.reset()
chunk = None; ci = 10
for t in range(0, 400):
    if t >= 163 and ci >= 10:
        rec = get_step(env, obs)
        if t < 785:
            gt = np.clip(alo + ((demo_actions[t:t+10,:7]+1)/2)*(ahi-alo), -1, 1)
        send({'agentview': rec['agentview'], 'wrist': rec['wrist'], 'state': rec['state'], 'language': LANGUAGE})
        chunk = np.clip(np.asarray(recv()['actions'], dtype=np.float32), -1, 1); ci = 0
        se = float(np.abs(rec['state'][:7]-demo_states[min(t,784)][:7]).max()) if t < 785 else 9
        mae = float(np.abs(chunk[:10]-gt).mean()) if t < 775 else -1
        gerr = float(np.abs(chunk[0,6]-gt[0,6])) if t < 785 else -1
        nut = env.sim.data.body_xpos[nut_id]
        print(f't={t:3d} state_err={se:.3f} chunk_MAE={mae:.4f} grip_err={gerr:.2f} pred_grip={chunk[0,6]:+.2f} gt_grip={gt[0,6]:+.2f} nut_z={nut[2]:.3f} nut_xy=({nut[0]:.3f},{nut[1]:.3f})', flush=True)
    act = demo_actions[t] if t < 163 else chunk[ci]
    ci += 1
    obs, _, _, _ = env.step(act)
env.close(); sock.close()
