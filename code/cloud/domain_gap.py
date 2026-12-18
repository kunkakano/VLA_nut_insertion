import os, sys, socket, pickle, struct
import numpy as np
sys.path.insert(0,'/root/vla_rl'); os.chdir('/root/FluxVLA'); sys.path.insert(0,'/root/FluxVLA'); os.environ['MUJOCO_GL']='egl'
from mmengine import Config
from fluxvla.engines import build_dataset_from_cfg
cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
all_stats = cfg.train_dataloader.dataset.dataset_statistics; st = all_stats['nut_insert']
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])
d = ds.__getitem__(0, all_stats)
imgs = np.asarray(d['images'])
tr_agent = np.transpose(np.clip((imgs[:3]*0.5+0.5)*255,0,255).round().astype(np.uint8),(1,2,0))
tr_wrist = np.transpose(np.clip((imgs[3:]*0.5+0.5)*255,0,255).round().astype(np.uint8),(1,2,0))
lo=np.asarray(st['proprio']['min']); hi=np.asarray(st['proprio']['max'])
raw_state = lo + (np.asarray(d['states'])[:8]+1)/2*(hi-lo)
alo=np.asarray(st['action']['min']); ahi=np.asarray(st['action']['max'])
gt = np.clip(alo + (np.asarray(d['actions'])[:10,:7]+1)/2*(ahi-alo), -1, 1)
from task_env import make_env, get_step, LANGUAGE
env = make_env(horizon=300); np.random.seed(1); obs=env.reset(); rec = get_step(env, obs)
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
def query(a,w,s):
    send({'agentview':a,'wrist':w,'state':s,'language':LANGUAGE}); return np.asarray(recv()['actions'])[:10,:7]
A = query(tr_agent, tr_wrist, raw_state)
B = query(rec['agentview'], rec['wrist'], rec['state'])
print('GT chunk pos0', np.round(gt[0,:3],3), 'grip', gt[0,6])
print('train-frame pred pos0', np.round(A[0,:3],3), 'grip', A[0,6], 'MAE vs GT', np.round(np.abs(A-gt).mean(0),3))
print('eval-render pred pos0', np.round(B[0,:3],3), 'grip', B[0,6], 'MAE vs GT', np.round(np.abs(B-gt).mean(0),3))
print('A vs B mean abs per dim', np.round(np.abs(A-B).mean(0),3))
env.close(); sock.close()
