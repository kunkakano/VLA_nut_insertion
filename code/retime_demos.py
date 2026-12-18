#!/usr/bin/env python3
"""把 300 条 FSM 示教的"固定等待段"压缩掉，生成马尔可夫化的示教。

规则（按示教验证）：
- 检测关节/夹爪都静止的保持段（长度>=10，且该段起始夹爪指令为闭合 +1）；
- 归一化：除最后一段（释放前的等待）保留 20 帧外，其余段只保留 5 帧；
- 依赖物理（未压缩时）的候选按 [5,..,5,20] → [8,..,8,20] → [12,..,12,20] → [20]*n → 原样 依次回放验证，
  取第一个"压缩后仍能仿真成功（hold 10）"的；
- 每段压缩后重新编码两条 mp4，npz 的 state/action/meta 同步，写 manifest。

输出: data/raw_retimed/ + retime_report.jsonl
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.pop('MUJOCO_GL', None)
warnings.filterwarnings('ignore')
import cv2
import numpy as np
from robosuite.controllers import load_controller_config
import robosuite as suite

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data/raw'
OUT = ROOT / 'data/raw_retimed'
FPS = 20


def detect_hold_runs(state, action):
    still = (np.abs(np.diff(state[:, :7], axis=0)).max(axis=1) < 1e-3) & \
            (np.abs(np.diff(state[:, 7])) < 2e-4)
    runs, t0 = [], None
    for t, ok in enumerate(still):
        if ok and t0 is None:
            t0 = t + 1
        if (not ok) and t0 is not None:
            runs.append((t0, t))
            t0 = None
    if t0 is not None:
        runs.append((t0, len(still)))
    return [(x, y) for x, y in runs if (y - x) >= 10 and action[x, 6] > 0]


def kept_mask(n, runs, ks):
    keep = np.ones(n, dtype=bool)
    for (x, y), k in zip(runs, ks):
        keep[x + k:y] = False
    return keep


def make_candidates(runs):
    n = len(runs)
    cands = []
    if n == 0:
        return [('orig', None)]
    for name, klist in [
        ('aggr5', [5] * (n - 1) + [20]),
        ('aggr8', [8] * (n - 1) + [20]),
        ('aggr12', [12] * (n - 1) + [20]),
        ('safe20', [20] * n),
        ('safe30', [30] * n),
    ]:
        cands.append((name, klist))
    cands.append(('orig', None))
    return cands


class Replayer:
    def __init__(self):
        cc = load_controller_config(default_controller='OSC_POSE')
        self.env = suite.make(
            env_name='NutAssemblyRound', robots='Panda', controller_configs=cc,
            has_renderer=False, has_offscreen_renderer=False,
            use_camera_obs=False, horizon=3000, control_freq=20)

    def check(self, seed, actions, state0):
        env = self.env
        np.random.seed(int(seed))
        obs = env.reset()
        st = obs.get('robot0_gripper_qpos')
        cur_state = np.concatenate([
            np.asarray(env.robots[0]._joint_positions, dtype=np.float32),
            [np.asarray(obs['robot0_gripper_qpos'], dtype=np.float32)[0] -
             np.asarray(obs['robot0_gripper_qpos'], dtype=np.float32)[1]]])
        if np.abs(cur_state - state0).max() > 2e-2:
            return False, -1
        hold = 0
        for t in range(len(actions) + 100):
            act = actions[t] if t < len(actions) else \
                np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
            obs, _, _, _ = env.step(act)
            if env._check_success():
                hold += 1
            else:
                hold = 0
            if hold >= 10:
                return True, t
        return False, -1


def process(ep_args):
    rec, = ep_args
    import warnings as _w
    _w.filterwarnings('ignore')
    ep_id = rec['episode_id']
    z = np.load(RAW / f'episode_{ep_id:06d}.npz')
    state, action = np.asarray(z['state'], np.float32), np.asarray(z['action'], np.float32)
    meta = json.loads(str(z['meta']))
    runs = detect_hold_runs(state, action)
    cands = make_candidates(runs)
    rep = Replayer()
    chosen, chosen_ks, keep, n_kept, verify = None, None, None, None, None
    for name, ks in cands:
        keep_ = np.ones(len(state), bool) if ks is None else kept_mask(len(state), runs, ks)
        st_ = state[keep_]
        ok, step = rep.check(meta['seed'], action[keep_], st_[0])
        if ok:
            chosen, chosen_ks, keep, n_kept, verify = name, ks, keep_, int(keep_.sum()), step
            break
    if chosen is None:
        return {'episode_id': ep_id, 'ok': False, 'runs': runs}
    # 写 npz
    lang = str(z['language'])
    new_meta = dict(meta)
    new_meta['steps'] = n_kept
    new_meta['retime'] = {'rule': chosen, 'ks': chosen_ks, 'runs': [list(r) for r in runs],
                          'orig_steps': int(len(state))}
    np.savez_compressed(
        OUT / f'episode_{ep_id:06d}.npz',
        state=state[keep], action=action[keep],
        language=z['language'], success=np.array(True),
        meta=np.array(json.dumps(new_meta)))
    # 写视频
    for short in ('agentview', 'wrist'):
        cap = cv2.VideoCapture(str(RAW / f'episode_{ep_id:06d}_{short}.mp4'))
        writer = cv2.VideoWriter(str(OUT / f'episode_{ep_id:06d}_{short}.mp4'),
                                 cv2.VideoWriter_fourcc(*'mp4v'), FPS, (224, 224))
        idx = 0
        while True:
            ok_, fr = cap.read()
            if not ok_:
                break
            if keep[idx]:
                writer.write(fr)
            idx += 1
        cap.release(); writer.release()
        if idx != len(state):
            return {'episode_id': ep_id, 'ok': False, 'reason': f'{short} frames {idx} != {len(state)}'}
    return {'episode_id': ep_id, 'ok': True, 'rule': chosen, 'ks': chosen_ks,
            'n_runs': len(runs), 'kept': n_kept, 'orig': int(len(state)),
            'verify_step': verify, 'runs': [list(r) for r in runs]}


def main():
    manifest = [json.loads(l) for l in open(RAW / 'manifest.jsonl', encoding='utf-8')]
    manifest.sort(key=lambda r: r['episode_id'])
    if OUT.exists():
        import shutil
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    t0 = time.time()
    from multiprocessing import Pool
    nproc = min(10, os.cpu_count() or 1)
    print(f'processing {len(manifest)} episodes with {nproc} workers', flush=True)
    out_records = []
    with Pool(nproc) as pool:
        for i, res in enumerate(pool.imap_unordered(process, [(r,) for r in manifest])):
            out_records.append(res)
            if not res['ok'] or (i + 1) % 25 == 0:
                print(f'  {i + 1}/{len(manifest)} {res}', flush=True)
    # manifest + report
    rec_by_id = {r['episode_id']: r for r in out_records}
    mf_out, ns = [], 0
    for r in manifest:
        eid = r['episode_id']
        rr = rec_by_id[eid]
        if not rr['ok']:
            continue
        z = np.load(OUT / f'episode_{eid:06d}.npz')
        r2 = dict(r)
        r2['steps'] = int(z['state'].shape[0])
        r2['retime'] = {'rule': rr['rule']}
        mf_out.append(r2)
        ns += 1
    (OUT / 'manifest.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n'
                                                 for x in mf_out), encoding='utf-8')
    (ROOT / 'retime_report.jsonl').write_text(''.join(
        json.dumps(x, ensure_ascii=False) + '\n' for x in out_records), encoding='utf-8')
    rules = {}
    for r in out_records:
        if r['ok']:
            rules[r['rule']] = rules.get(r['rule'], 0) + 1
    print(f'done: {ns}/{len(manifest)} episodes kept, rules={rules}, '
          f'time={time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
