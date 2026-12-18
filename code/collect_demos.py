"""示范数据采集（第一部分 ②）。

用法：
    python collect_demos.py --num 300
    python collect_demos.py --num 5 --out data/raw --seed 0

行为：
- 用 FSM 专家策略跑 NutAssemblyRound（干净示范，不注入任何扰动）
- 只保留「FSM 走到 DONE 且 env._check_success() 为真、再保持 hold_steps 步仍成功」的 episode
- 每步记录：双视角 RGB（mp4 视频）+ state(8) + action(7) + language
- 支持断点续采：扫描 data/raw 里已有的 episode_*.npz 继续编号
- 每个成功 episode 输出：
    data/raw/episode_000001.npz
    data/raw/episode_000001_agentview.mp4
    data/raw/episode_000001_wrist.mp4
  并追加一行 data/raw/manifest.jsonl
"""

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

from fsm_view import FSMExpert
from task_env import CAMERAS, IMG_SIZE, LANGUAGE, get_step, make_env

NUT_BODY = "RoundNut_main"
FPS = 20


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num", type=int, default=300, help="目标成功 episode 数")
    p.add_argument("--out", type=str, default="data/raw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=1500, help="单 episode 最大步数")
    p.add_argument("--hold-steps", type=int, default=10, help="结束后保持成功的检查步数")
    return p.parse_args()


def list_episodes(out_dir):
    return sorted(glob.glob(os.path.join(out_dir, "episode_*.npz")))


def run_episode(env, seed_ep, out_dir, ep_id, max_steps, hold_steps):
    """跑一个 episode；成功则保存并返回 (True, info)，失败返回 (False, info)。

    seed_ep 由主循环按 (base_seed, ep_id, retry) 计算，保证：
    - 失败重试时同一 ep_id 换一个种子（避免死循环）
    - 断点续采时新 ep_id 不会和已采过的种子重复
    """
    np.random.seed(seed_ep)
    obs = env.reset()
    expert = FSMExpert(env, obs)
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
        rec = get_step(env, obs)
        # 视频统一存 RGB->BGR 给 OpenCV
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

    # 成功判定：FSM 走到 DONE 且 env 判定成功，并再保持 hold_steps 步仍成功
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
        }, ensure_ascii=False) + "\n")
    return True, info_out


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    env = make_env()

    existing = list_episodes(args.out)
    next_id = max([int(os.path.basename(f).split("_")[1].split(".")[0]) for f in existing], default=0) + 1
    success_count = len(existing)
    attempts = 0
    retry = 0
    t_start = time.time()
    print(f"已有成功 episode {success_count} 条，目标 {args.num}，从 episode_{next_id:06d} 开始")

    while success_count < args.num:
        attempts += 1
        seed_ep = args.seed * 1000000 + next_id * 1000 + retry
        ok, info = run_episode(env, seed_ep, args.out, next_id, args.max_steps, args.hold_steps)
        if ok:
            success_count += 1
            next_id += 1
            retry = 0
            elapsed = time.time() - t_start
            eta = elapsed / success_count * (args.num - success_count)
            print(f"[{success_count}/{args.num}] episode_{next_id-1:06d} 成功  steps={info['steps']}  "
                  f"用时={info['seconds']:.1f}s  总耗时={elapsed/60:.1f}min  预计还剩={eta/60:.1f}min")
        else:
            retry += 1
            print(f"  [丢弃] 尝试#{attempts} state={info['state']} done={info['done']} "
                  f"steps={info['steps']} 用时={info['seconds']:.1f}s")

    print(f"\n完成：{success_count} 条成功 episode（尝试 {attempts} 次），总耗时 {(time.time()-t_start)/60:.1f} min")
    env.close()


if __name__ == "__main__":
    main()
