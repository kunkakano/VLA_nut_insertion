"""第一部分数据质量自检（对应 01_任务场景设计 §7）。

检查项：
  raw      : 300 条 npz、state(8)/action(7)/长度对齐/无 NaN/language 一致、视频存在且抽样帧数一致、manifest 行数
  stats    : data/stats/norm_stats.json 与 raw 重算结果一致；std=0 维度有记录
  lerobot  : data/lerobot（v2.1）meta/episodes/info/帧数/300 个 parquet；抽样 state/action/图像与 raw 精确一致

用法：
    python check_data.py
"""

import argparse
import glob
import io
import json
import os

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

LANGUAGE = "insert the nut onto the peg"
NUT_BODY = "RoundNut_main"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--lerobot", default="data/lerobot")
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()
    ok = True

    # ---------------- raw ----------------
    files = sorted(glob.glob(os.path.join(args.raw, "episode_*.npz")))
    print(f"[raw] episodes: {len(files)}")
    if len(files) != 300:
        print("  !! 期望 300 条"); ok = False

    lens = []
    sum_s = np.zeros(8); sum2_s = np.zeros(8)
    sum_a = np.zeros(7); sum2_a = np.zeros(7)
    n = 0; bad = 0
    for f in files:
        z = np.load(f, allow_pickle=False)
        s = np.asarray(z["state"], dtype=np.float64)
        a = np.asarray(z["action"], dtype=np.float64)
        if s.shape[1] != 8 or a.shape[1] != 7 or s.shape[0] != a.shape[0]:
            bad += 1; continue
        if not np.isfinite(s).all() or not np.isfinite(a).all():
            bad += 1; continue
        if str(z["language"]) != LANGUAGE or not bool(z["success"]):
            bad += 1; continue
        lens.append(s.shape[0])
        sum_s += s.sum(0); sum2_s += (s ** 2).sum(0)
        sum_a += a.sum(0); sum2_a += (a ** 2).sum(0)
        n += s.shape[0]
    lens = np.array(lens)
    print(f"  bad episodes: {bad}; frames: {n}; steps min/mean/max: {lens.min()}/{lens.mean():.1f}/{lens.max()}")
    if bad:
        ok = False

    # 视频抽样校核（to_lerobot 转换时已逐条校验帧数 == T）
    if not args.skip_video and cv2 is not None:
        vbad = 0
        sample_idx = list(range(0, len(files), 25))
        if (len(files) - 1) not in sample_idx:
            sample_idx.append(len(files) - 1)
        for i in sample_idx:
            eid = os.path.basename(files[i]).split("_")[1].split(".")[0]
            T = np.load(files[i], allow_pickle=False)["state"].shape[0]
            for cam in ("agentview", "wrist"):
                p = os.path.join(args.raw, f"episode_{eid}_{cam}.mp4")
                if not os.path.exists(p):
                    vbad += 1; continue
                cap = cv2.VideoCapture(p)
                if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != T:
                    vbad += 1
                cap.release()
        print(f"  video frame-count check (sampled {len(sample_idx)} episodes): mismatches/missing = {vbad}")
        if vbad:
            ok = False

    # manifest
    mpath = os.path.join(args.raw, "manifest.jsonl")
    if os.path.exists(mpath):
        ml = [json.loads(l) for l in open(mpath)]
        print(f"  manifest lines: {len(ml)}")
        if len(ml) != len(files):
            ok = False
    else:
        print("  !! manifest.jsonl missing"); ok = False

    # ---------------- norm stats ----------------
    npath = "data/stats/norm_stats.json"
    if os.path.exists(npath):
        st = json.load(open(npath))
        ms = sum_s / n; ss = np.sqrt(np.maximum(sum2_s / n - ms * ms, 0))
        ma = sum_a / n; sa = np.sqrt(np.maximum(sum2_a / n - ma * ma, 0))
        d1 = float(np.max(np.abs(np.array(st["state"]["mean"]) - ms)) + np.max(np.abs(np.array(st["state"]["std"]) - ss)))
        d2 = float(np.max(np.abs(np.array(st["action"]["mean"]) - ma)) + np.max(np.abs(np.array(st["action"]["std"]) - sa)))
        print(f"  norm_stats vs recompute max diff: state={d1:.2e} action={d2:.2e}")
        if d1 > 1e-6 or d2 > 1e-6:
            ok = False
        print(f"  zero_std_dims: {st['meta'].get('zero_std_dims')}")
    else:
        print("  !! data/stats/norm_stats.json missing"); ok = False

    # ---------------- lerobot（轻量；不整体加载 9.6G） ----------------
    lroot = args.lerobot
    info_path = os.path.join(lroot, "meta", "info.json")
    if not os.path.exists(info_path):
        print("[lerobot] not built yet -> skip")
    else:
        info = json.load(open(info_path))
        print(f"[lerobot] codebase={info.get('codebase_version')} episodes={info.get('total_episodes')} "
              f"frames={info.get('total_frames')} fps={info.get('fps')}")
        if info.get("total_episodes") != len(files) or info.get("total_frames") != n:
            print("  !! episodes/frames mismatch"); ok = False
        feat = info["features"]
        need = ["observation.images.agentview", "observation.images.wrist", "observation.state", "action"]
        print("  features:", list(feat.keys()))
        if any(k not in feat for k in need):
            print("  !! missing features"); ok = False
        eps = [json.loads(l) for l in open(os.path.join(lroot, "meta", "episodes.jsonl"))]
        est = [json.loads(l) for l in open(os.path.join(lroot, "meta", "episodes_stats.jsonl"))]
        tasks = [json.loads(l) for l in open(os.path.join(lroot, "meta", "tasks.jsonl"))]
        pq = glob.glob(os.path.join(lroot, "data", "chunk-*", "*.parquet"))
        has_stats = os.path.exists(os.path.join(lroot, "meta", "stats.json"))
        print(f"  episodes.jsonl={len(eps)} stats.json={has_stats} episodes_stats={len(est)} tasks={len(tasks)} parquets={len(pq)}")
        if len(eps) != len(files) or sum(e["length"] for e in eps) != n or len(pq) != len(files) or not has_stats:
            ok = False
        if tasks != [{"task_index": 0, "task": LANGUAGE}]:
            print("  !! tasks mismatch:", tasks[:2]); ok = False

        try:
            import pandas as pd
            from PIL import Image
        except Exception:
            pd = None
        if pd is not None:
            # 抽样 3 条 episode 核对 state/action/图像；episode 号在 lerobot 里从 0 重编号
            for ei in [0, len(files) // 2, len(files) - 1]:
                pf = sorted(glob.glob(os.path.join(lroot, "data", "chunk-*", f"episode_{ei:06d}.parquet")))
                if not pf:
                    print(f"  !! parquet for ep {ei} missing"); ok = False; continue
                df = pd.read_parquet(pf[0])
                z = np.load(files[ei], allow_pickle=False)
                T = z["state"].shape[0]
                ds_s = np.stack(df["observation.state"].values).astype(np.float32)
                ds_a = np.stack(df["action"].values).astype(np.float32)
                ds_state = max(float(np.abs(ds_s - z["state"]).max()), float(np.abs(ds_a - z["action"]).max()))
                # 图像：抽第 10 帧，与 raw mp4 解码帧比对（PNG 无损，应完全一致）
                fr = 10
                im_cell = df["observation.images.agentview"].iloc[fr]
                pil = Image.open(io.BytesIO(im_cell["bytes"])).convert("RGB")
                im_pq = np.asarray(pil)
                cap = cv2.VideoCapture(os.path.join(args.raw, os.path.basename(files[ei]).replace(".npz", "_agentview.mp4")))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
                okv, im_raw = cap.read(); cap.release()
                im_raw = cv2.cvtColor(im_raw, cv2.COLOR_BGR2RGB)
                img_diff = int(np.abs(im_pq.astype(int) - im_raw.astype(int)).max())
                print(f"  sample ep{ei}: rows={len(df)}/{T} state/action_diff={ds_state:.2e} "
                      f"img{tuple(im_pq.shape)} diff_vs_raw_frame={img_diff}")
                if len(df) != T or ds_state > 1e-6 or img_diff > 2:
                    ok = False

    print("\nRESULT:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
