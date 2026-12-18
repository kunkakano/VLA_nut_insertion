import os, sys, socket, pickle, struct
import numpy as np
sys.path.insert(0,'/root/vla_rl'); os.chdir('/root/FluxVLA'); sys.path.insert(0,'/root/FluxVLA'); os.environ['MUJOCO_GL']='egl'
from mmengine import Config
from fluxvla.engines import build_dataset_from_cfg
cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
all_stats = cfg.train_dataloader.dataset.dataset_statistics
ds = build_dataset_from_cfg(cfg.train_dataloader.dataset.datasets[0])
demo_actions = np.stack([np.asarray(ds.dataset[t]['action'], dtype=np.float32) for t in range(785)])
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
for K in [220, 230, 240, 276, 350, 500]:
    np.random.seed(1); obs = env.reset()
    hold = 0; chunk = None; ci = 10; success_step = None; maxz = 0; mind = 9; first_close = None
    for t in range(1000):
        if t < K:
            act = demo_actions[t]
        else:
            if chunk is None or ci >= 10:
                rec = get_step(env, obs)
                send({'agentview': rec['agentview'], 'wrist': rec['wrist'], 'state': rec['state'], 'language': LANGUAGE})
                chunk = np.clip(np.asarray(recv()['actions'], dtype=np.float32), -1, 1); ci = 0
            act = chunk[ci]; ci += 1
            if first_close is None and act[6] > 0.5: first_close = t
        obs, _, _, _ = env.step(act)
        nut = env.sim.data.body_xpos[nut_id]
        maxz = max(maxz, float(nut[2]))
        mind = min(mind, float(np.linalg.norm(nut[:2]-np.array([0.23,-0.10]))))
        if env._check_success(): hold += 1
        else: hold = 0
        if hold >= 10:
            success_step = t; break
    print(f'K={K:3d} success_step={success_step} maxz={maxz:.3f} mind={mind:.3f} first_close={first_close} nut_end={np.round(nut,3)}', flush=True)
env.close(); sock.close()
