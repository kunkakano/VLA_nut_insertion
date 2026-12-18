#!/usr/bin/env python3
"""本地 robosuite 评测：连云端 policy server 跑 rollout，统计成功率。

协议：与 policy_server.py 相同（4 字节长度 + pickle）；观测经 task_env.get_step 得到。
动作：执行策略输出的前 execute_horizon 步后重新查询（默认 10 步，即 0.5s）。

示例：
  python eval_policy.py --host 127.0.0.1 --port 9999 \
      --trials 20 --perturb none --seed 0 \
      --out experiments/exp01_il_vs_rl/il_none.jsonl
"""
import argparse
import json
import os
import pickle
import socket
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) or '.')
from task_env import (LANGUAGE, PERTURB_FORCE_STEPS, clear_force, get_step,
                      get_step_priv, inject_perturbation, make_env)

NUT_BODY = 'RoundNut_main'


def recv_msg(sock):
    hdr = b''
    while len(hdr) < 4:
        b = sock.recv(4 - len(hdr))
        if not b:
            raise ConnectionError('server closed')
        hdr += b
    n = struct.unpack('>I', hdr)[0]
    data = b''
    while len(data) < n:
        b = sock.recv(n - len(data))
        if not b:
            raise ConnectionError('server closed')
        data += b
    return pickle.loads(data)


def send_msg(sock, obj):
    data = pickle.dumps(obj, protocol=4)
    sock.sendall(struct.pack('>I', len(data)) + data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=9999)
    ap.add_argument('--trials', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--perturb', default='none',
                    choices=['none', 'shift-light', 'shift-medium',
                             'shift-heavy', 'force-light', 'force-medium',
                             'force-heavy'])
    ap.add_argument('--inject-step', type=int, default=250)
    ap.add_argument('--inject-trigger', default='lifted',
                    choices=['step', 'lifted'])
    ap.add_argument('--lift-z', type=float, default=0.95)
    ap.add_argument('--execute-horizon', type=int, default=10)
    ap.add_argument('--hold-extend', action='store_true',
                    help='chunk 前 execute_horizon 步几乎静止时，执行完整 50 步（应对 FSM 固定等待）')
    ap.add_argument('--hold-threshold', type=float, default=0.02)
    ap.add_argument('--k-samples', type=int, default=1,
                    help='每个 query 取 K 次 flow 采样并平均')
    ap.add_argument('--noise-scale', type=float, default=1.0)
    ap.add_argument('--noise-seed', type=int, default=None)
    ap.add_argument('--max-steps', type=int, default=1500)
    ap.add_argument('--hold-steps', type=int, default=10)
    ap.add_argument('--env-horizon', type=int, default=2000)
    ap.add_argument('--priv', action='store_true', help='用 11 维特权状态（螺母 xy + 把手 yaw）发观测')
    ap.add_argument('--control-freq', type=int, default=20,
                    help='环境控制频率；20Hz=v1，10Hz=v2')
    ap.add_argument('--force-steps', type=int, default=PERTURB_FORCE_STEPS,
                    help='force 扰动持续步数（20Hz 下 2 步=0.1s；10Hz 用 1）')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    kind, level = ('none', None)
    if args.perturb != 'none':
        kind, level = args.perturb.split('-')

    sock = socket.create_connection((args.host, args.port), timeout=120)
    sock.settimeout(180)
    send_msg(sock, {'cmd': 'ping'})
    pong = recv_msg(sock)
    print('connected:', pong, flush=True)

    env = make_env(horizon=args.env_horizon, control_freq=args.control_freq)
    nut_id = env.sim.model.body_name2id(NUT_BODY)
    results = []
    n_ok = 0
    t_all = time.time()
    for trial in range(args.start, args.trials):
        seed_ep = args.seed * 10000 + trial
        np.random.seed(seed_ep)
        obs = env.reset()
        nut0 = env.sim.data.body_xpos[nut_id].copy()
        rng = np.random.default_rng(seed_ep)
        chunk = None
        chunk_horizon = args.execute_horizon
        chunk_idx = 0
        hold = 0
        success = False
        first_success_step = None
        injected = False
        inject_step_actual = None
        force_left = 0
        n_queries = 0
        infer_total = 0.0
        max_nut_z = -1.0
        min_peg_dist = 9.0
        peg_id = env.sim.model.body_name2id('peg2')
        t0 = time.time()
        step = 0
        env_done = False
        for step in range(args.max_steps):
            if (not injected) and kind != 'none':
                if args.inject_trigger == 'lifted':
                    trigger = bool(
                        env.sim.data.body_xpos[nut_id][2] > args.lift_z)
                else:
                    trigger = (step == args.inject_step)
                if trigger:
                    inject_perturbation(env, kind=kind, level=level, rng=rng)
                    injected = True
                    inject_step_actual = step
                    if kind == 'force':
                        force_left = args.force_steps
            if force_left > 0:
                force_left -= 1
                if force_left == 0:
                    clear_force(env)

            if chunk is None or chunk_idx >= chunk_horizon:
                rec = (get_step_priv if args.priv else get_step)(env, obs)
                send_msg(sock, {
                    'agentview': rec['agentview'],
                    'wrist': rec['wrist'],
                    'state': rec['state'],
                    'language': LANGUAGE,
                    'k': args.k_samples,
                    'noise_scale': args.noise_scale,
                    'noise_seed': args.noise_seed,
                })
                resp = recv_msg(sock)
                if 'actions' not in resp:
                    raise RuntimeError(f'policy error: {resp}')
                chunk = np.asarray(resp['actions'], dtype=np.float32)
                chunk_idx = 0
                chunk_horizon = args.execute_horizon
                if args.hold_extend and np.abs(
                        chunk[:args.execute_horizon, :6]).max() < args.hold_threshold:
                    chunk_horizon = len(chunk)
                n_queries += 1
                infer_total += float(resp.get('infer_s', 0.0))
            action = np.clip(chunk[chunk_idx], -1.0, 1.0).astype(np.float32)
            chunk_idx += 1
            obs, reward, env_done, info = env.step(action)
            nut_now = env.sim.data.body_xpos[nut_id]
            peg_now = env.sim.data.body_xpos[peg_id]
            max_nut_z = max(max_nut_z, float(nut_now[2]))
            min_peg_dist = min(min_peg_dist,
                               float(np.linalg.norm(nut_now[:2] - peg_now[:2])))
            if env._check_success():
                if first_success_step is None:
                    first_success_step = step + 1
                hold += 1
                if hold >= args.hold_steps:
                    success = True
                    break
            else:
                hold = 0
            if env_done:
                break
        nut = env.sim.data.body_xpos[nut_id]
        rec_out = {
            'trial': trial,
            'seed_ep': seed_ep,
            'perturb': args.perturb,
            'inject_trigger': args.inject_trigger if kind != 'none' else None,
            'inject_step_arg': args.inject_step if kind != 'none' else None,
            'inject_step_actual': inject_step_actual,
            'injected': bool(injected),
            'success': bool(success),
            'steps': step + 1,
            'first_success_step': first_success_step,
            'queries': n_queries,
            'infer_s_total': round(infer_total, 2),
            'episode_s': round(time.time() - t0, 1),
            'nut0_xy': [round(float(nut0[0]), 4), round(float(nut0[1]), 4)],
            'nut_end_xyz': [round(float(x), 4) for x in nut],
            'max_nut_z': round(max_nut_z, 4),
            'min_peg_dist': round(min_peg_dist, 4),
        }
        results.append(rec_out)
        n_ok += int(success)
        print(f"trial {trial:02d}: success={success} steps={step + 1} "
              f"q={n_queries} first_ok={first_success_step} "
              f"t={rec_out['episode_s']:.0f}s", flush=True)
        if args.out:
            os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
            with open(args.out, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec_out, ensure_ascii=False) + '\n')
    total = args.trials - args.start
    summary = {
        'mode': 'eval_policy',
        'host': args.host, 'port': args.port,
        'perturb': args.perturb, 'seed': args.seed,
        'inject_trigger': args.inject_trigger,
        'inject_step': args.inject_step, 'lift_z': args.lift_z,
        'trials': [args.start, args.trials],
        'execute_horizon': args.execute_horizon,
        'max_steps': args.max_steps,
        'control_freq': args.control_freq,
        'priv': bool(args.priv),
        'force_steps': args.force_steps,
        'success': int(n_ok), 'success_rate': n_ok / max(total, 1),
        'wall_seconds': round(time.time() - t_all, 1),
        'out': args.out,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out.replace('.jsonl', '.summary.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    env.close()
    sock.close()


if __name__ == '__main__':
    main()
