# results/ — 评测结果索引

运行编号：M0 = `il_v2`，M1 = `il_v2_mixed`，M2 = `il_v2_mixed2`，M3 = `il_v2_priv`；数据集 D1–D5 见根目录 README §0。

同一协议：seed 0、10 Hz、execute_horizon=10、max_steps=900；`--priv` = S11 状态（螺母 x/y + 把手 yaw）。

| 目录 / 文件 | 运行 | 状态 | 结果（P0 无扰动） |
|---|---|---|---|
| `v2_20k/` | M0 | S8 | 2/20（10%）；P1 0/10 |
| `v2_mixed_20k/` | M1 | S8 | 3/20（15%）；P1 1/10；eh=5 1/10 |
| `v2_mixed2_40k/` | M2 | S8 | 4/20（20%）；P1 0/10 |
| `v2_priv_20k/` | M3 | S11 | 8/20（40%）；P1 2/10 |
| `v2_priv_20k/form/` | **M3 正式 4 × 50** | S11 | **40% / 42% / 12% / 4%** |
| `diag/` | 诊断（历史） | S8 | eh50 0/6、fixednoise 0/6、holdext 1/6、holdext10 0/10、K=4 0/6 |

- 每个 `.jsonl` 一行 = 一个 trial，字段：`success`、`max_nut_z`、`min_peg_dist`、`nut_end_xyz`、`steps`。
- `v2_priv_20k/form/formal_summary.txt`：M3 四档正式汇总（含失败分解）。
- `v2_mixed_20k/diag_20261217.txt`：canary / eh=5 / trace 判别实验记录。
- 目录 `il20k_eval/`、`v1_retimed_20k/`、`pilot_il2500_none.jsonl`、`local_eval_retimed20k_none.jsonl`
  为早期 20 Hz 数据的历史记录，不在正文范围。
