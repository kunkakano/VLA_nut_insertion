# data_meta/ — 数据集的元信息与归一化统计量

**数据集**（与 README §0 的 D1–D5 对应；完整数据不入库）

| 文件 | 数据集 | 内容 | 条数 | 帧数 | 状态 |
|---|---|---|---|---|---|
| `info_D1_clean_10hz.json` | D1 | 干净 FSM 示教 | 300 | 81,653 | S8 |
| `info_D2_noise_10hz.json` | D2 | + 动作噪声注入 | 600 | 140,611 | S8 |
| `info_D3_recovery_10hz.json` | D3 | 策略前缀 + FSM 接管 | 400 | 103,265 | S8 |
| `info_D4_clean_pose11d_10hz.json` | D4 | 位姿版干净示教 | 300 | 81,653 | S11 |
| `info_D5_noise_pose11d_10hz.json` | D5 | 位姿版噪声注入 | 600 | 140,611 | S11 |
| `info_legacy_v1_20hz.json` / `info_legacy_v1_retimed_20hz.json` | — | 早期 20 Hz 数据 | 300 | — | S8 |

**归一化统计量**（min–max；在对应数据上算一次，训练与推理复用）

| 文件 | 对应 | 状态维度 | 控制频率 |
|---|---|---|---|
| `stats_S8_20hz_legacy.json` | 早期 20 Hz 数据（v1） | S8 | 20 Hz |
| `stats_S8_10hz.json` | D1–D3（10 Hz 视觉版） | S8 | 10 Hz |
| `stats_S11_10hz.json` | D4–D5（10 Hz 位姿版） | S11 | 10 Hz |

每个 `info_*.json` 是 LeRobot v2.1 `meta/info.json` 的副本：codebase_version、fps、features（state/action shape）、
episodes、total_frames 等。原始数据不在本仓库（生成方式见 `docs/08_本地部署与复现.md`）。
