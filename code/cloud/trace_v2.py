import os, sys, socket, pickle, struct
import numpy as np
os.environ['MUJOCO_GL']='egl'
sys.path.insert(0,'/root/vla_rl'); os.chdir('/root/FluxVLA'); sys.path.insert(0,'/root/FluxVLA')
from task_env import get_step, make_env, LANGUAGE
env = make_env(horizon=2000, control_freq=10)
nut_id = env.sim.model.body_name2id('RoundNut_main')
sock = socket.create_connection(('127.0.0.1', 9999))
def send(o):
    b = pickle.dumps(o, protocol=4); sock.sendall(struct.pack('>I', len(b)) + b)
def recv():
    h = b''
    while len(h) < 4: h += sock.recv(4 - len(h))
    n = struct.unpack('>I', h)[0]; b = b''
    while len(b) < n: b += sock.recv(n - len(b))
    return pickle.loads(b)
send({'cmd': 'ping'}); recv()
for trial in [0, 1, 2]:
    seed = 0 * 10000 + trial
    np.random.seed(seed); obs = env.reset()
    q0 = np.asarray(env.robots[0]._joint_positions, dtype=np.float32).reshape(7).copy()
    chunk = None; ci = 10; first_close = None; maxq = 0.0; maxz = 0.878; nq = 0
    for t in range(0, 300):
        if chunk is None or ci >= 10:
            rec = get_step(env, obs)
            send({'agentview': rec['agentview'], 'wrist': rec['wrist'], 'state': rec['state'],
                  'language': LANGUAGE, 'k': 1, 'noise_scale': 1.0, 'noise_seed': None})
            chunk = np.clip(np.asarray(recv()['actions'], dtype=np.float32), -1, 1); ci = 0; nq += 1
        act = chunk[ci]; ci += 1
        if first_close is None and act[6] > 0.5: first_close = t
        obs, _, _, _ = env.step(act)
        q = np.asarray(env.robots[0]._joint_positions, dtype=np.float32).reshape(7)
        dq = float(np.abs(q - q0).max()); maxq = max(maxq, dq)
        nut = env.sim.data.body_xpos[nut_id]; maxz = max(maxz, float(nut[2]))
        if t % 20 == 0:
            g = obs['robot0_gripper_qpos']
            print(f'trial={trial} t={t:3d} max|dq|={dq:.3f} grip={float(g[0]-g[1]):.3f} nutz={nut[2]:.3f} '
                  f'act_abs={np.abs(act[:6]).max():.3f} grip_a={act[6]:+.0f}', flush=True)
    ok = bool(env._check_success())
    print(f'== trial={trial} queries={nq} first_close={first_close} max|dq|={maxq:.3f} maxz={maxz:.3f} success={ok}', flush=True)
env.close(); sock.close()
