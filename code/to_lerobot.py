"""把 data/raw 的原始示范转成 LeRobot v2.1 数据集（data/lerobot）。

格式与本地 `Pi0/lerobot-mujoco-tutorial` 验证过的 pi0 数据集一致（v2.1）：
    data/lerobot/
    ├── data/chunk-000/episode_000000.parquet
    ├── meta/{info.json, stats.json, episodes.jsonl, episodes_stats.jsonl, tasks.jsonl}

features：
- observation.images.agentview : (224,224,3) image（第三人称）
- observation.images.wrist     : (224,224,3) image（手腕）
- observation.state            : (8,) float32 = 7 关节角 + 夹爪开合宽度
- action                       : (7,) float32 = OSC_POSE delta + gripper

运行环境：需要 lerobot 库（当前用 tutorial 的 venv）：
    <tutorial-venv>/bin/python to_lerobot.py

用法：
    python to_lerobot.py [--raw data/raw] [--out data/lerobot]
"""

import argparse
import glob
import os
import shutil

import cv2
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

LANGUAGE = "insert the nut onto the peg"
FPS = 20

FEATURES = {
    "observation.images.agentview": {
        "dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channels"],
    },
    "observation.images.wrist": {
        "dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channels"],
    },
    "observation.state": {
        "dtype": "float32", "shape": (8,), "names": ["state"],
    },
    "action": {
        "dtype": "float32", "shape": (7,), "names": ["action"],
    },
}


def read_video(path, expected):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != expected:
        raise ValueError(f"{path}: video frames {len(frames)} != data frames {expected}")
    return frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/lerobot")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.raw, "episode_*.npz")))
    if not files:
        raise SystemExit(f"no episodes in {args.raw}")
    print(f"raw episodes: {len(files)}")

    if os.path.exists(args.out):
        shutil.rmtree(args.out)

    ds = LeRobotDataset.create(
        repo_id="nut_peg_insert",
        root=args.out,
        fps=FPS,
        features=FEATURES,
        robot_type="panda",
        image_writer_processes=0,
        image_writer_threads=8,
    )

    for k, f in enumerate(files):
        z = np.load(f, allow_pickle=False)
        state = z["state"].astype(np.float32)
        action = z["action"].astype(np.float32)
        T = state.shape[0]
        eid = os.path.basename(f).split("_")[1].split(".")[0]
        av = read_video(os.path.join(args.raw, f"episode_{eid}_agentview.mp4"), T)
        wr = read_video(os.path.join(args.raw, f"episode_{eid}_wrist.mp4"), T)
        for t in range(T):
            ds.add_frame({
                "observation.images.agentview": av[t],
                "observation.images.wrist": wr[t],
                "observation.state": state[t],
                "action": action[t],
            }, task=LANGUAGE)
        ds.save_episode()
        if (k + 1) % 5 == 0 or k == 0:
            print(f"[{k + 1}/{len(files)}] episode {eid} saved ({T} frames)", flush=True)

    # 这个版本的 LeRobot 在 save_episode 里只更新 meta.stats（内存），不会写 meta/stats.json；
    # 补写一下（与 lerobot 官方 write_stats 格式一致）。
    from lerobot.common.datasets.utils import write_stats
    write_stats(ds.meta.stats, ds.root)
    print("wrote meta/stats.json")

    print("done ->", args.out)


if __name__ == "__main__":
    main()
