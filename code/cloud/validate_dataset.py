#!/usr/bin/env python3
"""验证 FluxVLA-format 数据集 + 本任务 transforms + 契约⑤统计量 的加载正确性。"""
import os
import sys
import time

import numpy as np

REPO = '/root/FluxVLA'
os.chdir(REPO)
sys.path.insert(0, REPO)

from mmengine import Config  # noqa: E402
from fluxvla.engines import build_dataset_from_cfg  # noqa: E402


def main():
    cfg = Config.fromfile('configs/pi05/pi05_paligemma_nut_insert_lora.py')
    ds_cfg = cfg.train_dataloader.dataset.datasets[0]
    stats = cfg.train_dataloader.dataset.dataset_statistics
    print('statistic_name:', ds_cfg.get('statistic_name', 'private'))

    t0 = time.time()
    ds = build_dataset_from_cfg(ds_cfg)
    print(f'build dataset: {time.time() - t0:.1f}s')
    print('len(ds):', len(ds), 'rows:', len(ds.dataset),
          'episodes:', len(ds.episodes), 'tasks:', len(ds.tasks[0]))
    print('first episode:', ds.episodes[0], 'last:', ds.episodes[-1])
    print('video_path template:', ds.info[0].get('video_path'))
    print('chunks_size:', ds.info[0].get('chunks_size'))

    L = len(ds)
    for idx in [0, L // 3, L // 2, L - 1, L - 51, L - 50]:
        t0 = time.time()
        d = ds.__getitem__(idx, stats)
        dt = time.time() - t0
        row = ds.dataset[idx]
        states = np.asarray(d['states'])
        actions = np.asarray(d['actions'])
        print(f'\n--- idx {idx} ({dt * 1000:.0f} ms) keys={sorted(d.keys())}')
        print('episode_index:', int(row['episode_index']),
              'frame_index:', int(row['frame_index']),
              'timestamp:', float(row['timestamp']))
        print('raw state:', np.asarray(row['observation.state'])[:4],
              '-> states[:8]:', states[:8],
              'pad tail:', states[8:12], 'states shape', states.shape)
        # 归一化核对
        low = np.array(stats['nut_insert']['proprio']['min'])
        high = np.array(stats['nut_insert']['proprio']['max'])
        span = high - low
        raw_state = np.asarray(row['observation.state'])
        recalc = np.where(span != 0,
                          (raw_state - low) / np.where(span != 0, span + 1e-6, 1.0) * 2.0 - 1.0,
                          0.0)
        print('state norm diff:', float(np.abs(recalc - states[:8]).max()),
              'state norm range:', float(np.min(states[:8])), float(np.max(states[:8])))
        print('actions shape:', actions.shape, 'pad tail max:',
              float(np.abs(actions[:, 7:]).max()))
        print('action_masks shape:', np.asarray(d['action_masks']).shape,
              'sum:', float(np.asarray(d['action_masks']).sum()))
        imgs = np.asarray(d['images'])
        print('images:', imgs.shape, imgs.dtype, 'range',
              float(imgs.min()), float(imgs.max()))
        print('lang_tokens:', np.asarray(d['lang_tokens']).shape,
              'valid:', int(np.asarray(d['lang_masks']).sum()))
        prompt = d.get('prompt', '')
        print('prompt:', repr(prompt[:140]))
        print('task_description:', repr(d.get('task_description')))


if __name__ == '__main__':
    main()
