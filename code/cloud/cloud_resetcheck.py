import os, sys, numpy as np
sys.path.insert(0,'/root/vla_rl'); os.environ['MUJOCO_GL']='egl'
from task_env import make_env, NUT_BODY
import robosuite
env = make_env(horizon=500)
np.random.seed(1); env.reset()
nut_id = env.sim.model.body_name2id(NUT_BODY)
print('robosuite', robosuite.__version__, 'cloud seed1 nut', np.round(env.sim.data.body_xpos[nut_id][:2],3), 'expected demo(-0.112,-0.177)')
np.random.seed(0); env.reset()
print('cloud seed0 nut', np.round(env.sim.data.body_xpos[nut_id][:2],3))
env.close()
