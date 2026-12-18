"""v2 示范数据采集（10Hz + 状态触发 FSM V2）。

与 v1 (collect_demos.py, 20Hz) 的差异：
- control_freq=10（每步 0.1s），FPS=10；episode 步数 ~200-450（v1 ~700）
- FSM = fsm_v2.FSMExpertV2：夹爪闭合改状态触发（width <= 0.0325）、
  SETTLE1/SETTLE2=0、RELEASE=8（v1: 61/41/41/61 固定等待）
- 种子与 v1 原 300 条保持同一套初始摆放：ep i<=6 用 seed=i，i>=7 用 seed=i*1000（+retry）
- npz/meta/manifest 多记录 fps/control_freq/fsm 版本

用法：
    python collect_demos_v2.py --num 300 --out data/raw_v2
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
    p.add_argument("--num", type=int, default=300, help="目标成功 episode 数")
    p.add_argument("--out", type=str, default="data/raw_v2p")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=1200, help="单 episode 最大步数")
    p.add_argument("--hold-steps", type=int, default=10, help="结束后保持成功的检查步数(1s@10Hz)")
    return p.parse_args()


def list_episodes(out_dir):
    return sorted(glob.glob(os.path.join(out_dir, "episode_*.npz")))


def run_episode(env, seed_ep, out_dir, ep_id, max_steps, hold_steps):
    np.random.seed(seed_ep)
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

    for step in range(max_steps):
        action = expert.act(obs)
        rec = get_step_priv(env, obs)
        w_av.write(cv2.cvtColor(rec["agentview"], cv2.COLOR_RGB2BGR))
        w_wr.write(cv2.cvtColor(rec["wrist"], cv2.COLOR_RGB2BGR))
        states.append(rec["state"])
        actions.append(np.asarray(action, dtype=np.float32))
        obs, reward, done, info = env.step(action)
        if expert.state == "DONE" or done:
            break

    w_av.release()
    w_wr.release()
    info_out = {"steps": step + 1, "state": expert.state, "done": bool(done), "seconds": time.time() - t0}

    ok = (expert.state == "DONE") and bool(env._check_success())
    if ok:
        for _ in range(hold_steps):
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
        "hold_steps": hold_steps,
        "fps": FPS,
        "control_freq": CONTROL_FREQ,
        "fsm": "v2",
        "priv": True,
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
        base = next_id if next_id <= 6 else next_id * 1000
        seed_ep = args.seed * 1000000 + base + retry
        ok, info = run_episode(env, seed_ep, args.out, next_id, args.max_steps, args.hold_steps)
        if ok:
            success_count += 1
            next_id += 1
            retry = 0
            elapsed = time.time() - t_start
            eta = elapsed / success_count * (args.num - success_count)
            print(f"[{success_count}/{args.num}] episode_{next_id-1:06d} 成功  steps={info['steps']}  "
                  f"用时={info['seconds']:.1f}s  总耗时={elapsed/60:.1f}min  预计还剩={eta/60:.1f}min", flush=True)
        else:
            retry += 1
            print(f"  [丢弃] 尝试#{attempts} state={info['state']} done={info['done']} "
                  f"steps={info['steps']} 用时={info['seconds']:.1f}s", flush=True)

    print(f"\n完成：{success_count} 条成功 episode（尝试 {attempts} 次），总耗时 {(time.time()-t_start)/60:.1f} min")
    env.close()


if __name__ == "__main__":
    main()
