import os, sys, socket, pickle, struct, json
import numpy as np
os.environ['MUJOCO_GL']='egl'
sys.path.insert(0,'/root/vla_rl'); os.chdir('/root/FluxVLA'); sys.path.insert(0,'/root/FluxVLA')
import pyarrow.parquet as pq
DATA='/root/FluxVLA/datasets/nut_insert_lerobotv2.1_retimed'
t=pq.read_table(os.path.join(DATA,'data/chunk-000/episode_000000.parquet'), columns=['action','observation.state'])
demo_a=np.asarray([np.asarray(x,dtype=np.float32) for x in t['action'].to_pylist()])
demo_s=np.asarray([np.asarray(x,dtype=np.float32) for x in t['observation.state'].to_pylist()])
from task_env import get_step, make_env, LANGUAGE
env=make_env(horizon=2500)
nut_id=env.sim.model.body_name2id('RoundNut_main')
sock=socket.create_connection(('127.0.0.1',9999))
def send(o):
    b=pickle.dumps(o,protocol=4); sock.sendall(struct.pack('>I',len(b))+b)
def recv():
    h=b''
    while len(h)<4: h+=sock.recv(4-len(h))
    n=struct.unpack('>I',h)[0]; b=b''
    while len(b)<n: b+=sock.recv(n-len(b))
    return pickle.loads(b)
send({'cmd':'ping'}); recv()
K=50
np.random.seed(1); obs=env.reset(); chunk=None; ci=10; first_close=None; first_lift=None
for t in range(0, 320):
    if t < K: act=demo_a[t]
    else:
        if chunk is None or ci>=10:
            rec=get_step(env,obs)
            send({'agentview':rec['agentview'],'wrist':rec['wrist'],'state':rec['state'],'language':LANGUAGE,'k':1,'noise_scale':1.0,'noise_seed':None})
            chunk=np.clip(np.asarray(recv()['actions'],dtype=np.float32),-1,1); ci=0
        act=chunk[ci]; ci+=1
        if first_close is None and act[6]>0.5: first_close=t
        if first_lift is None and abs(act[2])>0.2: first_lift=t
    obs,_,_,_=env.step(act)
    if t%10==0:
        rec=get_step(env,obs)
        se=float(np.abs(rec['state'][:7]-demo_s[min(t,len(demo_s)-1)][:7]).max())
        nut=env.sim.data.body_xpos[nut_id]
        print(f't={t:3d} dq={se:.3f} grip_w={rec["state"][7]:.3f} pol_grip={act[6]:+.0f} demo_grip={demo_a[t][6]:+.0f} nut_z={nut[2]:.3f} first_close={first_close} first_lift={first_lift}', flush=True)
print('demo close onset', int(np.argmax(demo_a[:,6]>0.5)), 'demo lift onset', int(next(i for i in range(len(demo_a)) if abs(demo_a[i,2])>0.2)))
env.close(); sock.close()
