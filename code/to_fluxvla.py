#!/usr/bin/env python3
"""把 data/raw 的示范转成 FluxVLA 训练用的 LeRobot v2.1 数据集（video features）。

与标准 LeRobot v2.1（图像字节存 parquet）不同，FluxVLA 的 ParquetDataset 要求：
  - meta/info.json 里相机是 dtype="video"、video_path 模板
  - 视频放在 videos/chunk-000/<video_key>/episode_XXXXXX.mp4
  - data/chunk-000/episode_XXXXXX.parquet 只存状态/动作/时间等标量列
    （observation.state, action, timestamp, frame_index, episode_index, index, task_index）

用法：
  python to_fluxvla.py --raw data/raw --out data/fluxvla/nut_insert_lerobotv2.1
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 20
CHUNKS_SIZE = 1000
VIDEO_KEYS = {
    "agentview": "observation.images.agentview",
    "wrist": "observation.images.wrist",
}
STATE_NAMES = [f"joint_{i}" for i in range(1, 8)] + ["gripper"]
_PRIV_EXTRA = ["nut_x", "nut_y", "yaw"]


def state_names_for(dim):
    if dim == len(STATE_NAMES):
        return STATE_NAMES
    if dim == len(STATE_NAMES) + len(_PRIV_EXTRA):
        return STATE_NAMES + _PRIV_EXTRA
    return [f"s{i}" for i in range(dim)]
ACTION_NAMES = ["dx", "dy", "dz", "dax", "day", "daz", "gripper"]


def read_frames(path, indices):
    cap = cv2.VideoCapture(str(path))
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, im = cap.read()
        if not ok:
            raise RuntimeError(f"failed to read frame {idx} from {path}")
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames)


def image_stats(video_path, n_samples=8):
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    idx = np.linspace(0, max(n - 1, 0), min(n_samples, n)).astype(int)
    imgs = read_frames(video_path, idx).astype(np.float32) / 255.0  # (N,H,W,3)
    flat = imgs.reshape(-1, 3)
    stats = {}
    for name, fn in (("min", np.min), ("max", np.max),
                     ("mean", np.mean), ("std", np.std)):
        vals = fn(flat, axis=0)
        stats[name] = [[[float(vals[c])]] for c in range(3)]
    stats["count"] = [int(flat.shape[0])]
    return stats


def scalar_stats(x, axis=0):
    x = np.asarray(x, dtype=np.float64)
    return {
        "min": np.min(x, axis=axis).tolist(),
        "max": np.max(x, axis=axis).tolist(),
        "mean": np.mean(x, axis=axis).tolist(),
        "std": np.std(x, axis=axis).tolist(),
        "q01": np.quantile(x, 0.01, axis=axis).tolist(),
        "q99": np.quantile(x, 0.99, axis=axis).tolist(),
        "count": [int(x.shape[0])],
    }


def build_info(n_episodes, total_frames, language, video_codec, fps=None, state_dim=8):
    if fps is None:
        fps = FPS
    features = {}
    for key in VIDEO_KEYS.values():
        features[key] = {
            "dtype": "video",
            "shape": [224, 224, 3],
            "names": ["height", "width", "rgb"],
            "info": {
                "video.height": 224,
                "video.width": 224,
                "video.codec": video_codec,
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": fps,
                "video.channels": 3,
                "has_audio": False,
            },
        }
    features["observation.state"] = {
        "dtype": "float32",
        "shape": [state_dim],
        "names": {"motors": state_names_for(state_dim)},
    }
    features["action"] = {
        "dtype": "float32",
        "shape": [7],
        "names": {"motors": ACTION_NAMES},
    }
    for key, dtype in (("timestamp", "float32"), ("frame_index", "int64"),
                       ("episode_index", "int64"), ("index", "int64"),
                       ("task_index", "int64")):
        features[key] = {"dtype": dtype, "shape": [1], "names": None}
    return {
        "codebase_version": "v2.1",
        "robot_type": "panda",
        "total_episodes": n_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": n_episodes * len(VIDEO_KEYS),
        "total_chunks": (n_episodes + CHUNKS_SIZE - 1) // CHUNKS_SIZE,
        "chunks_size": CHUNKS_SIZE,
        "fps": fps,
        "splits": {"train": f"0:{n_episodes}"},
        "data_path": ("data/chunk-{episode_chunk:03d}/"
                      "episode_{episode_index:06d}.parquet"),
        "video_path": ("videos/chunk-{episode_chunk:03d}/{video_key}/"
                       "episode_{episode_index:06d}.mp4"),
        "features": features,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/fluxvla/nut_insert_lerobotv2.1")
    ap.add_argument("--fps", type=int, default=FPS, help="视频/时间戳帧率（v2=10）")
    args = ap.parse_args()
    raw = Path(args.raw)
    out = Path(args.out)
    fps = int(args.fps)
    if out.exists():
        shutil.rmtree(out)

    manifest = [json.loads(line) for line in
                open(raw / "manifest.jsonl", encoding="utf-8")]
    manifest.sort(key=lambda r: r["episode_id"])

    for sub in ("meta", "data/chunk-000"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for key in VIDEO_KEYS.values():
        (out / "videos" / "chunk-000" / key).mkdir(parents=True, exist_ok=True)

    episodes, episodes_stats = [], []
    state_dim = None
    global_index = 0
    total_frames = 0
    action_all = []
    state_all = []
    tasks = set()
    for i, rec in enumerate(manifest):
        ep_id = rec["episode_id"]
        z = np.load(raw / f"episode_{ep_id:06d}.npz")
        state = np.asarray(z["state"], dtype=np.float32)
        action = np.asarray(z["action"], dtype=np.float32)
        length = state.shape[0]
        if state_dim is None:
            state_dim = int(state.shape[1])
        assert int(state.shape[1]) == state_dim, (ep_id, state.shape, state_dim)
        assert action.shape[0] == length, (ep_id, state.shape, action.shape)
        language = str(z["language"])
        tasks.add(language)
        episodes.append({"episode_index": i, "tasks": [language],
                         "length": int(length)})

        # 视频（硬链接优先，省空间/时间）
        for short, key in VIDEO_KEYS.items():
            src = raw / f"episode_{ep_id:06d}_{short}.mp4"
            dst = out / "videos" / "chunk-000" / key / f"episode_{i:06d}.mp4"
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)

        # parquet（list<float32> 显式 schema，和 FluxVLA 参考数据一致）
        ts = np.arange(length, dtype=np.float32) / fps
        table = pa.table({
            "observation.state":
                pa.array([row.tolist() for row in state],
                         type=pa.list_(pa.float32())),
            "action":
                pa.array([row.tolist() for row in action],
                         type=pa.list_(pa.float32())),
            "timestamp": pa.array(ts, type=pa.float32()),
            "frame_index": pa.array(np.arange(length), type=pa.int64()),
            "episode_index": pa.array(np.full(length, i, dtype=np.int64), type=pa.int64()),
            "index": pa.array(np.arange(global_index, global_index + length),
                              type=pa.int64()),
            "task_index": pa.array(np.zeros(length, dtype=np.int64), type=pa.int64()),
        })
        pq.write_table(table, out / "data" / "chunk-000" /
                       f"episode_{i:06d}.parquet")

        # 每 episode 统计（FluxVLA 只读它当元数据；归一化用契约 ⑤ 的固定统计量）
        stats = {
            "observation.images.agentview": image_stats(
                raw / f"episode_{ep_id:06d}_agentview.mp4"),
            "observation.images.wrist": image_stats(
                raw / f"episode_{ep_id:06d}_wrist.mp4"),
            "observation.state": scalar_stats(state),
            "action": scalar_stats(action),
            "timestamp": scalar_stats(ts[:, None]),
            "frame_index": scalar_stats(np.arange(length)[:, None]),
            "episode_index": scalar_stats(np.full((length, 1), i)),
            "index": scalar_stats(
                np.arange(global_index, global_index + length)[:, None]),
            "task_index": scalar_stats(np.zeros((length, 1))),
        }
        episodes_stats.append({"episode_index": i, "stats": stats})

        state_all.append(state)
        action_all.append(action)
        global_index += length
        total_frames += length
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(manifest)} episodes", flush=True)

    assert len(tasks) == 1, tasks
    language = next(iter(tasks))

    # meta
    meta = out / "meta"
    (meta / "episodes.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes),
        encoding="utf-8")
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": language},
                   ensure_ascii=False) + "\n", encoding="utf-8")
    (meta / "episodes_stats.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n"
                for e in episodes_stats), encoding="utf-8")
    (meta / "info.json").write_text(
        json.dumps(build_info(len(manifest), total_frames, language,
                              video_codec="mp4v", fps=fps, state_dim=state_dim),
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (meta / "fluxvla_dataset_version.json").write_text(
        '{\n  "version": "3.0.0"\n}\n', encoding="utf-8")

    # 全局统计（仅作参考；训练用契约 ⑤ 那份）
    state_all = np.concatenate(state_all, axis=0)
    action_all = np.concatenate(action_all, axis=0)
    global_stats = {
        "observation.state": scalar_stats(state_all),
        "action": scalar_stats(action_all),
        "timestamp": {},
    }
    (meta / "stats.json").write_text(
        json.dumps(global_stats, ensure_ascii=False, indent=2),
        encoding="utf-8")

    print(f"done: {len(manifest)} episodes, {total_frames} frames, "
          f"{global_index} global index")
    print("state mean", state_all.mean(0).round(4).tolist())
    print("action mean", action_all.mean(0).round(4).tolist())


if __name__ == "__main__":
    main()
