"""任务环境封装（第一部分）：NutAssemblyRound（螺母套柱）+ 双相机 + 扰动接口。

契约对应：
- ① 任务：带随机扰动的精准插入（用 NutAssemblyRound 作为"螺母套柱"替身任务）
- ② 数据：双视角 RGB + 状态 + 动作 + 语言（由 collect_demos.py 记录）
- ⑤ 归一化统计量：在采集/转换阶段算一次，全程复用

观测字段（get_step 的输出）：
- agentview : (224,224,3) uint8，第三人称相机，已上下翻转为自然方向
- wrist     : (224,224,3) uint8，手腕相机，已上下翻转为自然方向
- state     : (8,) float32 = [7 个关节角 (rad), 夹爪开合宽度 (m, 0 闭合~0.042 张开)]
动作：7 维 OSC_POSE [dx, dy, dz, dax, day, daz, grip]（grip: -1 张开, +1 闭合）
语言：LANGUAGE 常量
"""

import numpy as np
import robosuite as suite
from robosuite.controllers import load_controller_config

# ---- 定死的常量（后面 03/04/05 都引用这些，不要各写各的）----
LANGUAGE = "insert the nut onto the peg"
CAMERAS = ["agentview", "robot0_eye_in_hand"]
IMG_SIZE = 224
CONTROL_FREQ = 20
NUT_BODY = "RoundNut_main"

# 扰动分档（只用于 RL 训练 / 评测；采示范数据时绝不注入）
PERTURB_SHIFT = {"light": 0.01, "medium": 0.02, "heavy": 0.03}   # 随机方向平移 (m)
# 实测标定（持续 2 步 = 0.1s，螺母 19.4g、静摩擦≈0.19N）：0.23N≈1.1cm，0.27N≈2.7cm，0.30N≈4.5cm
PERTURB_FORCE = {"light": 0.23, "medium": 0.27, "heavy": 0.30}   # 水平外力 (N)
PERTURB_FORCE_STEPS = 2                                          # 外力持续步数


def make_env(horizon=2000, control_freq=CONTROL_FREQ):
    """创建带双相机 + 离屏渲染的任务环境（control_freq 默认 20，v2 数据用 10）。"""
    cc = load_controller_config(default_controller="OSC_POSE")
    return suite.make(
        env_name="NutAssemblyRound",
        robots="Panda",
        controller_configs=cc,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=CAMERAS,
        camera_heights=IMG_SIZE,
        camera_widths=IMG_SIZE,
        camera_depths=False,
        render_camera="agentview",
        horizon=horizon,
        control_freq=control_freq,
    )


# ---------------- 扰动接口（RL 训练 / 评测用） ----------------

def _nut_addr(env):
    """螺母自由关节在 qpos 中的起始地址。"""
    bid = env.sim.model.body_name2id(NUT_BODY)
    jid = env.sim.model.body_jntadr[bid]
    return env.sim.model.jnt_qposadr[jid]


def shift_nut(env, dx, dy):
    """位置扰动：直接把螺母平移 (dx, dy)。"""
    adr = _nut_addr(env)
    env.sim.data.qpos[adr] += dx
    env.sim.data.qpos[adr + 1] += dy
    env.sim.forward()


def force_nut(env, level="light", rng=None):
    """外力扰动：给螺母施加随机水平方向力。调用方需在 PERTURB_FORCE_STEPS 步后 clear_force。"""
    rng = rng or np.random.default_rng()
    bid = env.sim.model.body_name2id(NUT_BODY)
    f = PERTURB_FORCE[level]
    ang = rng.uniform(0, 2 * np.pi)
    env.sim.data.xfrc_applied[bid, :3] = (f * np.cos(ang), f * np.sin(ang), 0.0)


def clear_force(env):
    """清掉外力扰动。"""
    bid = env.sim.model.body_name2id(NUT_BODY)
    env.sim.data.xfrc_applied[bid, :3] = 0.0


def inject_perturbation(env, kind="shift", level="light", rng=None):
    """注入一次扰动。kind='shift' 瞬时平移；kind='force' 施加持续 PERTURB_FORCE_STEPS 步的力。"""
    if kind == "shift":
        rng = rng or np.random.default_rng()
        r = PERTURB_SHIFT[level]
        ang = rng.uniform(0, 2 * np.pi)
        shift_nut(env, r * np.cos(ang), r * np.sin(ang))
    elif kind == "force":
        force_nut(env, level=level, rng=rng)
    else:
        raise ValueError(f"unknown perturbation kind: {kind}")


# ---------------- 观测提取（训练数据字段） ----------------

def get_step(env, obs):
    """把 robosuite 的 obs 转成训练数据字段（图像做上下翻转，变成自然方向）。"""
    q = np.asarray(env.robots[0]._joint_positions, dtype=np.float32).reshape(7)
    g = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
    state = np.concatenate([q, [g[0] - g[1]]]).astype(np.float32)
    return {
        "agentview": np.ascontiguousarray(obs["agentview_image"][::-1]),
        "wrist": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1]),
        "state": state,
    }

# ---------------- 特权位姿状态（D：消融诊断用，state 8 -> 11 维） ----------------
HANDLE_SITE = "RoundNut_handle_site"
PRIV_STATE_DIM = 11


def _priv_ids(env):
    ids = getattr(env, '_priv_ids', None)
    if ids is None:
        ids = (env.sim.model.body_name2id(NUT_BODY),
               env.sim.model.site_name2id(HANDLE_SITE))
        env._priv_ids = ids
    return ids


def priv_extra(env):
    """螺母 xy + 把手朝向 yaw（弧度）。与 FSM 专家用的真值一致。"""
    nut_id, handle_id = _priv_ids(env)
    nut = env.sim.data.body_xpos[nut_id]
    handle = env.sim.data.site_xpos[handle_id]
    yaw = float(np.arctan2(handle[1] - nut[1], handle[0] - nut[0]))
    return np.array([nut[0], nut[1], yaw], dtype=np.float32)


def get_step_priv(env, obs):
    """get_step + 把螺母 xy / 把手 yaw 拼进 state（11 维）。"""
    rec = get_step(env, obs)
    rec['state'] = np.concatenate([rec['state'], priv_extra(env)]).astype(np.float32)
    return rec
