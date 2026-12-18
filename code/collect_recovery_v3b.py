"""3B 策略前缀 + FSM v2 接管采集（在云端跑：策略 server 同机 127.0.0.1:9999）。

每条 episode：
  1. 用当前策略（20k adapter 模型）从 reset 跑 k 步（k ~ U(k_min, k_max)）——让策略自然漂移
  2. 从第 k 步的观测实例化 FSMExpertV2 接管，一路跑完
  3. 只记录「接管帧之后」的 (状态/图像/动作)（专家动作），成功（DONE + hold 10）才保存
覆盖：策略真实漂移状态（|dq| 可达 1.4 rad）+ 专家纠正动作 → 直接补 BC 缺失的空间纠正分布。

用法（云端）：
    python /root/vla_rl/collect_recovery_v3b.py --num 20 --out /root/vla_rl/raw_recovery_v3b_test
    python /root/vla_rl/collect_recovery_v3b.py --num 400 --out /root/vla_rl/raw_recovery_v3b
"""

import argparse
import glob
import json
import os
import pickle
import socket
import struct
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsm_v2 import FSMExpertV2
from task_env import LANGUAGE, IMG_SIZE, get_step, make_env

NUT_BODY = "RoundNut_main"
FPS = 10
CONTROL_FREQ = 10


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num", type=int, default=400)
    p.add_argument("--out", type=str, default="/root/vla_rl/raw_recovery_v3b")
    p.add_argument("--seed-base", type=int, default=2000000, help="seed = seed_base + ep_id*1000 + retry")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9999)
    p.add_argument("--max-steps", type=int, default=1200)
    p.add_argument("--hold-steps", type=int, default=10)
    p.add_argument("--k-min", type=int, default=0)
    p.add_argument("--k-max", type=int, default=200, help="策略前缀步数均匀采样 [k_min, k_max]")
    p.add_argument("--execute-horizon", type=int, default=10)
    return p.parse_args()


def send_msg(sock, obj):
    data = pickle.dumps(obj, protocol=4)
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_msg(sock):
    hdr = b""
    while len(hdr) < 4:
        b = sock.recv(4 - len(hdr))
        if not b:
            raise ConnectionError("server closed")
        hdr += b
    n = struct.unpack(">I", hdr)[0]
    data = b""
    while len(data) < n:
        b = sock.recv(n - len(data))
        if not b:
            raise ConnectionError("server closed")
        data += b
    return pickle.loads(data)


def list_episodes(out_dir):
    return sorted(glob.glob(os.path.join(out_dir, "episode_*.npz")))


def run_episode(env, sock, seed_ep, out_dir, ep_id, args):
    np.random.seed(seed_ep)
    rng = np.random.default_rng(seed_ep + 1)
    obs = env.reset()
    k = int(rng.integers(args.k_min, args.k_max + 1))
    nut0 = None
    # ---- 1) 策略前缀 k 步（不记录）----
    chunk = None
    ci = args.execute_horizon
    prefix_ok = True
    for t in range(k):
        if chunk is None or ci >= args.execute_horizon:
            rec = get_step(env, obs)
            send_msg(sock, {
                "agentview": rec["agentview"], "wrist": rec["wrist"], "state": rec["state"],
                "language": LANGUAGE, "k": 1, "noise_scale": 1.0, "noise_seed": None,
            })
            chunk = np.clip(np.asarray(recv_msg(sock)["actions"], dtype=np.float32), -1, 1)
            ci = 0
        act = chunk[ci]
        ci += 1
        obs, reward, done, info = env.step(act)
        if done:
            prefix_ok = False
            break
    if not prefix_ok:
        return False, {"steps": k, "state": "prefix_done", "done": True, "k": k}

    # ---- 2) FSM v2 接管，从当前观测开始记录 ----
    nut_id = env.sim.model.body_name2id(NUT_BODY)
    nut0 = env.sim.data.body_xpos[nut_id].copy()
    expert = FSMExpertV2(env, obs)

    tmp_av = os.path.join(out_dir, f".tmp_ep{ep_id:06d}_agentview.mp4")
    tmp_wr = os.path.join(out_dir, f".tmp_ep{ep_id:06d}_wrist.mp4")
    w_av = cv2.VideoWriter(tmp_av, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (IMG_SIZE, IMG_SIZE))
    w_wr = cv2.VideoWriter(tmp_wr, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (IMG_SIZE, IMG_SIZE))
    states, actions = [], []
    t0 = time.time()
    total = 0
    for step in range(args.max_steps):
        action = expert.act(obs)
        rec = get_step(env, obs)
        w_av.write(cv2.cvtColor(rec["agentview"], cv2.COLOR_RGB2BGR))
        w_wr.write(cv2.cvtColor(rec["wrist"], cv2.COLOR_RGB2BGR))
        states.append(rec["state"])
        actions.append(np.asarray(action, dtype=np.float32))
        obs, reward, done, info = env.step(action)
        total = step + 1
        if expert.state == "DONE" or done:
            break

    w_av.release()
    w_wr.release()
    info_out = {"steps": total, "state": expert.state, "done": bool(done),
                "seconds": time.time() - t0, "k": k, "prefix_steps": k}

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
        "recovery": {"k": k, "k_min": args.k_min, "k_max": args.k_max,
                     "policy": "il_v2_step-020000_adapter"},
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
            "recovery": meta["recovery"],
        }, ensure_ascii=False) + "\n")
    return True, info_out


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    env = make_env(horizon=2000, control_freq=CONTROL_FREQ)
    sock = socket.create_connection((args.host, args.port), timeout=60)
    sock.settimeout(120)
    send_msg(sock, {"cmd": "ping"})
    print("connected:", recv_msg(sock), flush=True)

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
        ok, info = run_episode(env, sock, seed_ep, args.out, next_id, args)
        if ok:
            success_count += 1
            next_id += 1
            retry = 0
            elapsed = time.time() - t_start
            eta = elapsed / success_count * (args.num - success_count)
            print(f"[{success_count}/{args.num}] ep{next_id-1:06d} ok k={info['k']:3d} steps={info['steps']} "
                  f"用时={info['seconds']:.1f}s  总={elapsed/60:.1f}min 剩={eta/60:.1f}min", flush=True)
        else:
            retry += 1
            print(f"  [丢弃] #{attempts} k={info.get('k')} state={info['state']} done={info['done']} "
                  f"steps={info['steps']}", flush=True)

    print(f"\n完成：{success_count} 条成功 episode（尝试 {attempts} 次），总耗时 {(time.time()-t_start)/60:.1f} min")
    env.close()
    sock.close()


if __name__ == "__main__":
    main()
