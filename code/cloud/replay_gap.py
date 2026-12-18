import os, sys, socket, pickle, struct
import numpy as np
sys.path.insert(0,'/root/vla_rl'); os.chdir('/root/FluxVLA'); sys.path.insert(0,'/root/FluxVLA'); os.environ['MUJOCO_GL']='egl'
from mmengine import Config
from fluxvla.engines import build_dataset_from_cfg
cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
all_stats = cfg.train_dataloader.dataset.dataset_statistics; st=all_stats['nut_insert']
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])
alo=np.asarray(st['action']['min']); ahi=np.asarray(st['action']['max'])
from task_env import make_env, get_step, LANGUAGE
env = make_env(horizon=2000)
nut_id = env.sim.model.body_name2id('RoundNut_main')
np.random.seed(1); obs = env.reset()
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
sel = [0, 50, 100, 150, 163, 200, 250, 300, 400, 500, 600, 700]
for t in range(0, 701):
    if t in sel:
        rec = get_step(env, obs)
        raw_state = rec['state']
        d = ds.__getitem__(t, all_stats)
        imgs = np.asarray(d['images'])
        tr_agent = np.transpose(np.clip((imgs[:3]*0.5+0.5)*255,0,255).round().astype(np.uint8),(1,2,0))
        tr_wrist = np.transpose(np.clip((imgs[3:]*0.5+0.5)*255,0,255).round().astype(np.uint8),(1,2,0))
        gt = np.clip(alo + (np.asarray(d['actions'])[:10,:7]+1)/2*(ahi-alo), -1, 1)
        demo_state = np.asarray(ds.dataset[t]['observation.state'], dtype=np.float32)
        send({'agentview': rec['agentview'], 'wrist': rec['wrist'], 'state': raw_state, 'language': LANGUAGE}); B=np.asarray(recv()['actions'])[:10,:7]
        send({'agentview': tr_agent, 'wrist': tr_wrist, 'state': raw_state, 'language': LANGUAGE}); A=np.asarray(recv()['actions'])[:10,:7]
        nut = env.sim.data.body_xpos[nut_id]
        print(f't={t:3d} replay_state_err={np.abs(raw_state[:7]-demo_state[:7]).max():.3f} '
              f'MAE_train={np.abs(A-gt).mean():.3f} MAE_eval={np.abs(B-gt).mean():.3f} '
              f'A-B={np.abs(A-B).mean():.3f} nut_z={nut[2]:.3f}', flush=True)
    obs, _, _, _ = env.step(np.asarray(ds.dataset[t]['action'], dtype=np.float32))
env.close(); sock.close()
