#!/usr/bin/env python3
"""Record a rollout (M3 eval protocol) and save JPEG frames of successful trials."""
import argparse, json, os, pickle, socket, struct, sys, time
import numpy as np

sys.path.insert(0, '/root/vla_rl')
from task_env import LANGUAGE, get_step, get_step_priv, make_env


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
    ap.add_argument('--max-steps', type=int, default=900)
    ap.add_argument('--execute-horizon', type=int, default=10)
    ap.add_argument('--control-freq', type=int, default=10)
    ap.add_argument('--hold-steps', type=int, default=10)
    ap.add_argument('--priv', action='store_true')
    ap.add_argument('--k-samples', type=int, default=1)
    ap.add_argument('--noise-scale', type=float, default=1.0)
    ap.add_argument('--noise-seed', type=int, default=None)
    ap.add_argument('--out-dir', default='/root/vla_eval/v2_priv/media')
    ap.add_argument('--max-successes', type=int, default=1)
    ap.add_argument('--save-wrist', action='store_true')
    args = ap.parse_args()

    import cv2
    os.makedirs(args.out_dir, exist_ok=True)
    sock = socket.create_connection((args.host, args.port), timeout=180)
    sock.settimeout(300)
    send_msg(sock, {'cmd': 'ping'})
    print('connected:', recv_msg(sock), flush=True)
    env = make_env(horizon=2000, control_freq=args.control_freq)
    n_saved = 0
    for trial in range(args.trials):
        seed_ep = args.seed * 10000 + trial
        np.random.seed(seed_ep)
        obs = env.reset()
        frames_a = [obs['agentview_image'][::-1].copy()]
        frames_w = [obs['robot0_eye_in_hand_image'][::-1].copy()]
        chunk = None; chunk_idx = 0; chunk_horizon = args.execute_horizon
        hold = 0; success = False; step = 0; t0 = time.time()
        for step in range(args.max_steps):
            if chunk is None or chunk_idx >= chunk_horizon:
                rec = (get_step_priv if args.priv else get_step)(env, obs)
                send_msg(sock, {
                    'agentview': rec['agentview'], 'wrist': rec['wrist'],
                    'state': rec['state'], 'language': LANGUAGE,
                    'k': args.k_samples, 'noise_scale': args.noise_scale,
                    'noise_seed': args.noise_seed})
                resp = recv_msg(sock)
                if 'actions' not in resp:
                    raise RuntimeError(f'policy error: {resp}')
                chunk = np.asarray(resp['actions'], dtype=np.float32)
                chunk_idx = 0
                chunk_horizon = args.execute_horizon
            action = np.clip(chunk[chunk_idx], -1.0, 1.0).astype(np.float32)
            chunk_idx += 1
            obs, reward, env_done, info = env.step(action)
            frames_a.append(obs['agentview_image'][::-1].copy())
            frames_w.append(obs['robot0_eye_in_hand_image'][::-1].copy())
            if env._check_success():
                hold += 1
                if hold >= args.hold_steps:
                    success = True
                    break
            else:
                hold = 0
            if env_done:
                break
        print(f'trial {trial:02d}: success={success} steps={step+1} frames={len(frames_a)} t={time.time()-t0:.0f}s', flush=True)
        if success:
            d = os.path.join(args.out_dir, f'trial_{trial:02d}_seed{seed_ep}')
            os.makedirs(d, exist_ok=True)
            for i, f in enumerate(frames_a):
                cv2.imwrite(os.path.join(d, f'a_{i:04d}.jpg'), cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            if args.save_wrist:
                for i, f in enumerate(frames_w):
                    cv2.imwrite(os.path.join(d, f'w_{i:04d}.jpg'), cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            json.dump({'trial': trial, 'seed_ep': seed_ep, 'success': True,
                       'steps': step + 1, 'n_frames': len(frames_a)},
                      open(os.path.join(d, 'meta.json'), 'w'))
            n_saved += 1
            if n_saved >= args.max_successes:
                break
    env.close(); sock.close()
    print('done, saved', n_saved, flush=True)


if __name__ == '__main__':
    main()
