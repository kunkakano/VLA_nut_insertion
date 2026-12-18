import os, sys, socket, pickle, struct
import numpy as np
sys.path.insert(0, '/root/vla_rl'); os.chdir('/root/FluxVLA'); sys.path.insert(0,'/root/FluxVLA')
from mmengine import Config
from fluxvla.engines import build_dataset_from_cfg
cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
all_stats = cfg.train_dataloader.dataset.dataset_statistics
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])
d = ds.__getitem__(0, all_stats)
imgs = np.asarray(d['images']); st = np.asarray(d['states'])[:8]
lo = np.asarray(all_stats['nut_insert']['proprio']['min']); hi = np.asarray(all_stats['nut_insert']['proprio']['max'])
raw_state = lo + (st+1)/2*(hi-lo)
print('dataset f=0 raw state', np.round(raw_state, 4))
# eval env (EGL) initial obs for trial 1 (seed 1)
os.environ['MUJOCO_GL']='egl'
from task_env import make_env, get_step, LANGUAGE
env = make_env(horizon=2000)
np.random.seed(1); obs = env.reset(); rec = get_step(env, obs)
print('eval seed1 raw state  ', np.round(rec['state'], 4))
di = np.abs(rec['agentview'].astype(int)-np.transpose(np.clip((imgs[:3]*0.5+0.5)*255,0,255).round().astype(np.uint8),(1,2,0)).astype(int)).max()
dw = np.abs(rec['wrist'].astype(int)-np.transpose(np.clip((imgs[3:]*0.5+0.5)*255,0,255).round().astype(np.uint8),(1,2,0)).astype(int)).max()
print('image maxdiff agent/wrist', di, dw)
# repeat same query twice to measure stochasticity
sock = socket.create_connection(('127.0.0.1', 9999))
def send(o):
    data=pickle.dumps(o,protocol=4); sock.sendall(struct.pack('>I',len(data))+data)
def recv():
    hdr=b''
    while len(hdr)<4: hdr+=sock.recv(4-len(hdr))
    n=struct.unpack('>I',hdr)[0]; data=b''
    while len(data)<n: data+=sock.recv(n-len(data))
    return pickle.loads(data)
send({'cmd':'ping'}); recv()
send({'agentview': rec['agentview'], 'wrist': rec['wrist'], 'state': rec['state'], 'language': LANGUAGE})
a1 = np.asarray(recv()['actions'])
send({'agentview': rec['agentview'], 'wrist': rec['wrist'], 'state': rec['state'], 'language': LANGUAGE})
a2 = np.asarray(recv()['actions'])
print('repeat query: mean |diff| pos', float(np.abs(a1[:,:3]-a2[:,:3]).mean()), 'grip', float(np.abs(a1[:,6]-a2[:,6]).mean()), 'max', float(np.abs(a1-a2).max()))
print('first chunk pred (first 10) pos0', np.round(a1[0,:3],3), 'grip0', round(float(a1[0,6]),2))
env.close(); sock.close()
