"""FSM 成功率批量测试（无渲染，跑 N 个 episode 统计成功次数）。

用法：
    python headless_test.py [N]        # N 默认 10

成功判定使用 robosuite 自带的 env._check_success()（螺母套在 peg2 上）。
"""

import sys
import robosuite as suite
from robosuite.controllers import load_controller_config
from fsm_view import FSMExpert

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10

cc = load_controller_config(default_controller="OSC_POSE")
env = suite.make(
    env_name="NutAssemblyRound",
    robots="Panda",
    controller_configs=cc,
    has_renderer=False,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    horizon=3000,
)

ok = 0
for ep in range(N):
    obs = env.reset()
    expert = FSMExpert(env, obs)
    for step in range(2500):
        a = expert.act(obs)
        obs, r, done, info = env.step(a)
        if expert.state == "DONE" or done:
            break
    success = bool(env._check_success())
    ok += success
    print(f"ep{ep+1:02d}: success={success} 步骤={step} 终态={expert.state} "
          f"nut_z={obs['RoundNut_pos'][2]:.3f}")

print(f"\n成功率 {ok}/{N} = {ok / N * 100:.0f}%")
env.close()
