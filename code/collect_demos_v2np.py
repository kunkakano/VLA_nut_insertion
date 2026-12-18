"""3A 噪声注入示教采集（10Hz，FSM v2 + 动作噪声爆发）。

目的：给训练数据注入「轻微偏离状态 + 专家纠正」的样本，拓宽 VLA 学习的示教管，
    直接针对 Phase 0/Phase 2 诊断出的 BC 闭环漂移（空间轴）。
实现：每步以小概率启动噪声爆发（高斯/常数偏置），把噪声加到 FSM 动作上再执行；
    FSM 是状态机，下一步会自然纠正 → 录下的 (状态, 动作) 序列天然一致。
    噪声不加到夹爪维（第 7 维），位置/姿态加，clip 到 [-1,1]。
成功过滤与 v2 采集一致：FSM 到 DONE + env._check_success() + hold 10 步。

用法：
    python collect_demos_v2n.py --num 30 --out data/raw_v2n_test   # 小规模验证
    python collect_demos_v2n.py --num 600 --out data/raw_v2n      # 批量
"""

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

from fsm_v2 import FSMExpertV2
from task_env import LANGUAGE, IMG_SIZE, get_step_priv, make_env

NUT_BODY = "RoundNut_main"
FPS = 10
CONTROL_FREQ = 10


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num", type=int, default=600)
    p.add_argument("--out", type=str, default="data/raw_v2np")
    p.add_argument("--seed-base", type=int, default=3000000, help="seed = seed_base + ep_id*1000 + retry")
    p.add_argument("--max-steps", type=int, default=1200)
    p.add_argument("--hold-steps", type=int, default=10)
    p.add_argument("--burst-prob", type=float, default=0.06, help="每步启动高斯噪声爆发的概率")
    p.add_argument("--burst-len-max", type=int, default=3, help="高斯爆发持续 1..len 步")
    p.add_argument("--pos-sigma", type=float, default=0.04, help="位置噪声 sigma")
    p.add_argument("--rot-sigma", type=float, default=0.08, help="姿态(yaw)噪声 sigma")
    p.add_argument("--bias-prob", type=float, default=0.02, help="每步启动常数偏置爆发的概率")
    p.add_argument("--bias-len-max", type=int, default=4, help="偏置爆发持续 2..len 步")
    p.add_argument("--bias-sigma", type=float, default=0.06, help="偏置方向各维 sigma")
    return p.parse_args()


def list_episodes(out_dir):
    return sorted(glob.glob(os.path.join(out_dir, "episode_*.npz")))


def run_episode(env, seed_ep, out_dir, ep_id, args):
    np.random.seed(seed_ep)
    rng = np.random.default_rng(seed_ep + 1)
    obs = env.reset()
    expert = FSMExpertV2(env, obs)
    nut_id = env.sim.model.body_name2id(NUT_BODY)
    nut0 = env.sim.data.body_xpos[nut_id].copy()

    tmp_av = os.path.join(out_dir, f".tmp_ep{ep_id:06d}_agentview.mp4")
    tmp_wr = os.path.join(out_dir, f".tmp_ep{ep_id:06d}_wrist.mp4")
    w_av = cv2.VideoWriter(tmp_av, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (IMG_SIZE, IMG_SIZE))
    w_wr = cv2.VideoWriter(tmp_wr, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (IMG_SIZE, IMG_SIZE))
    states, actions = [], []
    t0 = time.time()

    burst_left = 0
    burst_type = None
    bias = np.zeros(3)
    n_bursts = 0
    for step in range(args.max_steps):
        action = np.asarray(expert.act(obs), dtype=np.float32)
        if burst_left > 0:
            if burst_type == "gauss":
                nz = rng.normal(0.0, [args.pos_sigma] * 3 + [0.0, 0.0, args.rot_sigma], size=6)
                action[:6] = np.clip(action[:6] + nz, -1.0, 1.0)
            else:
                action[:3] = np.clip(action[:3] + bias, -1.0, 1.0)
            burst_left -= 1
        else:
            if rng.random() < args.burst_prob:
                burst_type = "gauss"
                burst_left = int(rng.integers(1, args.burst_len_max + 1))
                n_bursts += 1
            elif rng.random() < args.bias_prob:
                burst_type = "bias"
                bias = rng.normal(0.0, args.bias_sigma, size=3)
                burst_left = int(rng.integers(2, args.bias_len_max + 1))
                n_bursts += 1
        rec = get_step_priv(env, obs)
        w_av.write(cv2.cvtColor(rec["agentview"], cv2.COLOR_RGB2BGR))
        w_wr.write(cv2.cvtColor(rec["wrist"], cv2.COLOR_RGB2BGR))
        states.append(rec["state"])
        actions.append(action)
        obs, reward, done, info = env.step(action)
        if expert.state == "DONE" or done:
            break

    w_av.release()
    w_wr.release()
    info_out = {"steps": step + 1, "state": expert.state, "done": bool(done),
                "seconds": time.time() - t0, "n_bursts": n_bursts}

    ok = (expert.state == "DONE") and bool(env._check_success())
    if ok:
        for _ in range(args.hold_steps):
            obs, reward, done, info = env.step(np.zeros(7))
            if not env._check_success():
                ok = False
                break

    if not ok:
        for f in (tmp_av, tmp_wr):
            if os.path.exists(f):
                os.remove(f)
        return False, info_out

    av_final = os.path.join(out_dir, f"episode_{ep_id:06d}_agentview.mp4")
    wr_final = os.path.join(out_dir, f"episode_{ep_id:06d}_wrist.mp4")
    os.replace(tmp_av, av_final)
    os.replace(tmp_wr, wr_final)

    npz_path = os.path.join(out_dir, f"episode_{ep_id:06d}.npz")
    meta = {
        "episode_id": ep_id,
        "steps": len(states),
        "language": LANGUAGE,
        "seed": seed_ep,
        "nut0_xy": [float(nut0[0]), float(nut0[1])],
        "hold_steps": args.hold_steps,
        "fps": FPS,
        "control_freq": CONTROL_FREQ,
        "fsm": "v2",
        "priv": True,
        "noise": {
            "burst_prob": args.burst_prob, "burst_len_max": args.burst_len_max,
            "pos_sigma": args.pos_sigma, "rot_sigma": args.rot_sigma,
            "bias_prob": args.bias_prob, "bias_sigma": args.bias_sigma,
            "bias_len_max": args.bias_len_max,
        },
        "n_bursts": n_bursts,
    }
    np.savez_compressed(
        npz_path,
        state=np.asarray(states, dtype=np.float32),
        action=np.asarray(actions, dtype=np.float32),
        language=np.array(LANGUAGE),
        success=np.array(True),
        meta=np.array(json.dumps(meta)),
    )
    with open(os.path.join(out_dir, "manifest.jsonl"), "a") as f:
        f.write(json.dumps({
            "episode_id": ep_id,
            "steps": len(states),
            "language": LANGUAGE,
            "success": True,
            "files": {
                "data": os.path.basename(npz_path),
                "agentview": os.path.basename(av_final),
                "wrist": os.path.basename(wr_final),
            },
            "nut0_xy": meta["nut0_xy"],
            "seconds": info_out["seconds"],
            "fps": FPS,
            "control_freq": CONTROL_FREQ,
            "noise": meta["noise"],
        }, ensure_ascii=False) + "\n")
    return True, info_out


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    env = make_env(horizon=2000, control_freq=CONTROL_FREQ)

    existing = list_episodes(args.out)
    next_id = max([int(os.path.basename(f).split("_")[1].split(".")[0]) for f in existing], default=0) + 1
    success_count = len(existing)
    attempts = 0
    retry = 0
    t_start = time.time()
    print(f"已有成功 episode {success_count} 条，目标 {args.num}，从 episode_{next_id:06d} 开始", flush=True)

    while success_count < args.num:
        attempts += 1
        seed_ep = args.seed_base + next_id * 1000 + retry
        ok, info = run_episode(env, seed_ep, args.out, next_id, args)
        if ok:
            success_count += 1
            next_id += 1
            retry = 0
            elapsed = time.time() - t_start
            eta = elapsed / success_count * (args.num - success_count)
            print(f"[{success_count}/{args.num}] ep{next_id-1:06d} ok steps={info['steps']} "
                  f"bursts={info['n_bursts']} 用时={info['seconds']:.1f}s  总={elapsed/60:.1f}min 剩={eta/60:.1f}min", flush=True)
        else:
            retry += 1
            print(f"  [丢弃] #{attempts} state={info['state']} done={info['done']} "
                  f"steps={info['steps']} bursts={info['n_bursts']}", flush=True)

    print(f"\n完成：{success_count} 条成功 episode（尝试 {attempts} 次），总耗时 {(time.time()-t_start)/60:.1f} min")
    env.close()


if __name__ == "__main__":
    main()
