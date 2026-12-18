"""计算并保存归一化统计量（契约 ⑤）—— 只算这一次，03/04/05 全程复用。

用法：
    python compute_norm_stats.py [--raw data/raw] [--out data/stats/norm_stats.json]

输出 JSON：
{
  "state":  {"mean": [8], "std": [8], "min": [8], "max": [8], "dim": 8},
  "action": {"mean": [7], "std": [7], "min": [7], "max": [7], "dim": 7},
  "meta":   {"n_episodes": 300, "n_frames": ..., "fps": 20, "source": "data/raw", ...}
}

注意：action 的 3、4 维（dax, day）在示范里恒为 0，std=0；训练侧做反归一化时需对 std 做下限保护
（例如 std = max(std, 1e-6) 或对这两维不归一化），不要把 0 当除数。meta 里记录了 zero_std_dims。
"""

import argparse
import glob
import json
import os

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/stats/norm_stats.json")
    p.add_argument("--fps", type=int, default=20)
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.raw, "episode_*.npz")))
    if not files:
        raise SystemExit(f"no episodes in {args.raw}")

    z0 = np.load(files[0], allow_pickle=False)
    sdim = int(np.asarray(z0["state"]).shape[1])
    adim = int(np.asarray(z0["action"]).shape[1])
    sum_s = np.zeros(sdim, dtype=np.float64)
    sum2_s = np.zeros(sdim, dtype=np.float64)
    sum_a = np.zeros(adim, dtype=np.float64)
    sum2_a = np.zeros(adim, dtype=np.float64)
    min_s = np.full(sdim, np.inf)
    max_s = np.full(sdim, -np.inf)
    min_a = np.full(adim, np.inf)
    max_a = np.full(adim, -np.inf)
    n = 0

    for f in files:
        z = np.load(f, allow_pickle=False)
        s = np.asarray(z["state"], dtype=np.float64)
        a = np.asarray(z["action"], dtype=np.float64)
        assert s.shape[1] == sdim and a.shape[1] == adim and s.shape[0] == a.shape[0], f
        sum_s += s.sum(0)
        sum2_s += (s * s).sum(0)
        sum_a += a.sum(0)
        sum2_a += (a * a).sum(0)
        min_s = np.minimum(min_s, s.min(0))
        max_s = np.maximum(max_s, s.max(0))
        min_a = np.minimum(min_a, a.min(0))
        max_a = np.maximum(max_a, a.max(0))
        n += s.shape[0]

    mean_s = sum_s / n
    std_s = np.sqrt(np.maximum(sum2_s / n - mean_s * mean_s, 0.0))
    mean_a = sum_a / n
    std_a = np.sqrt(np.maximum(sum2_a / n - mean_a * mean_a, 0.0))

    out = {
        "state": {
            "mean": mean_s.tolist(), "std": std_s.tolist(),
            "min": min_s.tolist(), "max": max_s.tolist(), "dim": sdim,
        },
        "action": {
            "mean": mean_a.tolist(), "std": std_a.tolist(),
            "min": min_a.tolist(), "max": max_a.tolist(), "dim": adim,
        },
        "meta": {
            "n_episodes": len(files),
            "n_frames": int(n),
            "fps": int(args.fps),
            "source": args.raw,
            "state_layout": ["joint1..joint7 (rad)", "gripper_width (m)"] + (["nut_x", "nut_y", "yaw(rad)"] if sdim == 11 else []),
            "action_layout": ["dx", "dy", "dz", "dax", "day", "daz", "gripper"],
            "zero_std_dims": {
                "state": [int(i) for i in range(sdim) if std_s[i] == 0],
                "action": [int(i) for i in range(adim) if std_a[i] == 0],
            },
            "std_floor_note": "std 为 0 的维度在反归一化时需做下限保护（如 std=max(std,1e-6) 或不归一化）",
        },
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"episodes={len(files)} frames={n}")
    print("state  mean", np.round(mean_s, 4).tolist())
    print("state  std ", np.round(std_s, 4).tolist())
    print("action mean", np.round(mean_a, 4).tolist())
    print("action std ", np.round(std_a, 4).tolist())
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
