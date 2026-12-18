# results/ — 评测结果索引

运行编号：M0 = `il_baseline`，M1 = `il_retimed`，M2 = `il_v2`，M3 = `il_v2_mixed`，
M4 = `il_v2_mixed2`，M5 = `il_v2_priv`。

同一协议：seed 0、10 Hz、execute_horizon=10、max_steps=900；`--priv` = 11-D 状态（螺母 x/y + 把手 yaw）。

| 目录 / 文件 | 运行 | 状态 | 结果（无扰动） |
|---|---|---|---|
| `il20k_eval/` | M0 | 8-D | 8 个 checkpoint 各 10 局 none 全 0 |
| `local_eval_retimed20k_none.jsonl` | M1 | 8-D | 0/10（笔记本同域渲染） |
| `pilot_il2500_none.jsonl` | M0 (2500 步) | 8-D | 0/10 |
| `v1_retimed_20k/` | M1 | 8-D | 1/20；hold-extend 1/15；light 0/10 |
| `v2_20k/` | M2 | 8-D | 2/20；light 0/10 |
| `v2_mixed_20k/` | M3 | 8-D | 3/20；light 1/10；eh=5 1/10 |
| `v2_mixed2_40k/` | M4 | 8-D | 4/20；light 0/10 |
| `v2_priv_20k/` | M5 | 11-D | 8/20；light 2/10 |
| `v2_priv_20k/form/` | **M5 正式 4×50** | 11-D | **40 % / 42 % / 12 % / 4 %** |
| `diag/` | M0–M2 | 8-D | eh50 0/6、fixednoise 0/6、holdext 1/6、holdext10 0/10、K=4 0/6 |

- 每个 `.jsonl` 一行 = 一个 trial，字段：`success`、`max_nut_z`、`min_peg_dist`、`nut_end_xyz`、`steps`
- `v2_priv_20k/form/formal_summary.txt`：M5 四档正式汇总（含失败分解）
- `v2_mixed_20k/diag_20261217.txt`：canary / eh=5 / trace 判别实验记录
