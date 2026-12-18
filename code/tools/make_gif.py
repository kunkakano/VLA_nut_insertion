#!/usr/bin/env python3
"""Build a GIF + MP4 from recorded rollouts (side-by-side agentview | wrist)."""
import argparse, glob, os
import numpy as np
from PIL import Image

def load(dirpath, prefix):
    files = sorted(glob.glob(os.path.join(dirpath, f'{prefix}_*.jpg')))
    return [Image.open(f).convert('RGB') for f in files]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frames_dir')
    ap.add_argument('--out-gif', default='out.gif')
    ap.add_argument('--out-mp4', default='')
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--speed', type=float, default=2.0)
    ap.add_argument('--max-frames', type=int, default=0, help='0 = all; else take every Nth')
    ap.add_argument('--colors', type=int, default=64)
    args = ap.parse_args()
    a = load(args.frames_dir, 'a'); w = load(args.frames_dir, 'w')
    n = min(len(a), len(w)) if w else len(a)
    if args.max_frames and args.max_frames < n:
        step = max(1, int(round(n / args.max_frames)))
        idx = list(range(0, n, step))
    else:
        idx = list(range(n))
    frames = []
    for i in idx:
        if w:
            f = Image.new('RGB', (a[i].width * 2, a[i].height))
            f.paste(a[i], (0, 0)); f.paste(w[i], (a[i].width, 0))
        else:
            f = a[i]
        frames.append(f)
    dur = int(1000 / (args.fps * args.speed))
    q = [f.quantize(colors=args.colors, method=Image.MEDIANCUT) for f in frames]
    q[0].save(args.out_gif, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True)
    print('gif', len(q), 'frames', os.path.getsize(args.out_gif) // 1024, 'KB', 'duration s ≈', len(q) * dur / 1000)
    if args.out_mp4:
        import cv2
        H, W = frames[0].height, frames[0].width
        vw = cv2.VideoWriter(args.out_mp4, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (W, H))
        for f in frames:
            vw.write(cv2.cvtColor(np.array(f), cv2.COLOR_RGB2BGR))
        vw.release()
        print('mp4', os.path.getsize(args.out_mp4) // 1024, 'KB')

if __name__ == '__main__':
    main()
