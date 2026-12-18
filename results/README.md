# experiments/exp01_il_vs_rl — 评测结果索引

所有评测都是同一协议：**seed 0、10Hz、execute_horizon=10、max_steps=900、成功=连续 10 步**；
`--priv` 表示喂 11 维特权状态（螺母 xy + 把手 yaw）。

| 目录 / 文件 | 模型 | 数据/状态 | 结果 |
|---|---|---|---|
| `il20k_eval/` | v1 baseline（20Hz） | raw v1，8 维 | 8 个 checkpoint × (none 10 + light 5) 全 0 |
| `local_eval_retimed20k_none.jsonl` | v1-retimed | 本地同域渲染，8 维 | 0/10（渲染域差非主因） |
| `pilot_il2500_none.jsonl` | v1 2500 步 pilot | 8 维 | 0/10 |
| `v1_retimed_20k/` | v1-retimed 20k | 8 维 | none 1/20；hold-extend 1/15；light 0/10 |
| `v2_20k/` | v2 clean 20k | 10Hz，8 维 | none 2/20；light 0/10 |
| `v2_mixed_20k/` | v2 mixed 20k | clean+noise+recovery，8 维 | none 3/20；light 1/10；eh5 1/10 |
| `v2_mixed2_40k/` | A（mixed 续 40k） | 同上，8 维 | none 4/20；light 0/10 |
| `v2_priv_20k/` | D（+位姿 20k，fresh） | 特权 clean+noise，11 维 | quick none 8/20；light 2/10 |
| `v2_priv_20k/form/` | **D 正式 4×50** | 同上 | **none 20/50 (40%)、light 21/50 (42%)、medium 6/50 (12%)、heavy 2/50 (4%)** |
| `diag/` | 诊断 | — | eh50 0/6、fixednoise 0/6、holdext 1/6、holdext10 0/10、k4 0/6 |

- `v2_priv_20k/form/formal_summary.txt`：四档正式汇总（含失败分解）
- `v2_mixed_20k/diag_20261217.txt`：canary / eh5 / trace 的判别实验记录
- 每个 `.jsonl` 一行 = 一个 trial（含 `success`、`max_nut_z`、`min_peg_dist`、`nut_end_xyz`、`steps`）

完整文件地图（本地+云端）见 `portfolio/vla_project/07_结果与文件清单.md`。
