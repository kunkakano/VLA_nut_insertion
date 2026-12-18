#!/usr/bin/env python3
"""汇总评测结果：各条件成功率 + 失败模式粗分类。"""
import glob
import json
import os
import sys


def classify(r):
    if r.get('success'):
        return 'success'
    z = r.get('nut_end_xyz', [0, 0, 0])[2]
    d = r.get('min_peg_dist', 9.0)
    if r.get('max_nut_z', 0) < 0.90:
        return 'never_lifted'
    if z > 0.88:
        return 'dropped_or_stuck_high'
    if d > 0.05:
        return 'not_near_peg'
    if d > 0.03:
        return 'near_peg_miss'
    return 'at_peg_not_seated'


def main(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        print('no files for', pattern)
        return
    for f in files:
        rows = [json.loads(line) for line in open(f)]
        n = len(rows)
        ok = sum(r['success'] for r in rows)
        cats = {}
        for r in rows:
            c = classify(r)
            cats[c] = cats.get(c, 0) + 1
        succ_steps = [r['steps'] for r in rows if r['success']]
        avg = sum(succ_steps) / len(succ_steps) if succ_steps else 0
        print(f"{os.path.basename(f):38s} n={n:3d} success={ok:3d} "
              f"({ok / max(n, 1) * 100:5.1f}%) avg_success_steps={avg:.0f} "
              f"episode_s={sum(r['episode_s'] for r in rows) / max(n, 1):.0f}")
        print('   failures:', ', '.join(f'{k}={v}' for k, v in
                                        sorted(cats.items(), key=lambda x: -x[1])))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         '/root/vla_eval/*.jsonl')
