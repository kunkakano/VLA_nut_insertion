import sys, time
sys.path.insert(0, '/root/vla_rl')
import numpy as np
from task_env import make_env, get_step, LANGUAGE
t0=time.time()
env = make_env(horizon=2000)
print('make_env', round(time.time()-t0,2),'s')
np.random.seed(0)
obs = env.reset()
rng = np.random.default_rng(0)
t0=time.time()
for i in range(20):
    obs, r, d, info = env.step(rng.uniform(-0.2,0.2,7).astype(np.float32))
rec = get_step(env, obs)
print('20 steps', round(time.time()-t0,2),'s; imgs', rec['agentview'].shape, rec['wrist'].shape, 'state', rec['state'].shape)
print('nut z', float(obs['RoundNut_pos'][2]))
env.close()
