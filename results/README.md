# results/ — 评测结果索引

命名与根目录 README §0 一致：**M0–M3** = 6 个模型运行中的 4 个（M0 干净基线 … M3 +位姿），
**P0–P3** = 无扰动 / 1 cm / 2 cm / 3 cm，**S8/S11** = 状态维度，**D1–D5** = 数据集。
同一协议：seed 0、10 Hz、execute_horizon = 10、max_steps = 900；success = 连续 10 步成功判定成立。
`--priv` = S11（螺母 x/y + 把手 yaw）状态。

## 目录

```
M0/quick/P0_none.jsonl      M0 干净基线（n=20）        成功 2/20 (10%)
M0/quick/P1_1cm.jsonl       M0 1 cm 扰动（n=10）        0/10
M1/quick/P0_none.jsonl      M1 干净+噪声+接管（n=20）   3/20 (15%)
M1/quick/P1_1cm.jsonl       M1 1 cm（n=10）             1/10
M2/quick/P0_none.jsonl      M2 M1 续训 40k（n=20）      4/20 (20%)
M2/quick/P1_1cm.jsonl       M2 1 cm（n=10）             0/10
M3/quick/P0_none.jsonl      M3 +位姿（n=20）            8/20 (40%)
M3/quick/P1_1cm.jsonl       M3 1 cm（n=10）             2/10
M3/formal/P0_none.jsonl     M3 正式 4×50 · 无扰动       20/50 (40%)
M3/formal/P1_1cm.jsonl      M3 正式 · 1 cm              21/50 (42%)
M3/formal/P2_2cm.jsonl      M3 正式 · 2 cm               6/50 (12%)
M3/formal/P3_3cm.jsonl      M3 正式 · 3 cm               2/50 (4%)
M3/formal/summary.txt       四档汇总（含失败分解）
diagnostics/                诊断实验（见下）
legacy_20hz/                早期 20 Hz 历史（不在正文范围，可忽略）
```

**diagnostics/**
| 文件 | 实验 | 结果 |
|---|---|---|
| `canary_trace_notes.txt` | teacher-forced canary + 闭环 trace 记录 | — |
| `chunk_horizon_5.jsonl` | 每次查询后执行 5 步（对比 10 步） | 1/10 |
| `chunk_horizon_50.jsonl` | 执行完整 50 步 chunk | 0/6 |
| `fixed_flow_noise.jsonl` | 固定 flow 噪声种子 | 0/6 |
| `hold_extend_6trials.jsonl` / `hold_extend_10trials.jsonl` | chunk 前 10 步近乎静止时执行完整 chunk | 1/6 / 0/10 |
| `K4_sample_average.jsonl` | 每次查询 K=4 个 flow 采样取平均 | 0/6 |

**legacy_20hz/**：`sweep_8checkpoints/`（8 个 checkpoint 的 none/light 扫描，全 0）、
`retimed_20k/`、`pilot_step2500_P0_none.jsonl`、`retimed_local_render_P0_none.jsonl`。

## 文件格式
每个 `.jsonl` 一行 = 一个 trial，字段：`success`、`steps`、`max_nut_z`、`min_peg_dist`、`nut_end_xyz`、
`inject_step_actual`、`injected` 等。`*.summary.json` 是聚合并发（quick 部分）。
