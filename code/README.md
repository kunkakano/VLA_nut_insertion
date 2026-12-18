# code/ — 代码地图

> 运行编号（与 README 一致）：M0 = `il_baseline`，M1 = `il_retimed`，M2 = `il_v2`，
> M3 = `il_v2_mixed`，M4 = `il_v2_mixed2`，M5 = `il_v2_priv`。

## 本地（笔记本）— `code/*.py`
| 文件 | 作用 |
|---|---|
| `task_env.py` | 任务环境封装（NutAssemblyRound、双相机 224×224、扰动接口、`get_step` / `get_step_priv` 11 维） |
| `fsm_v2.py` | **10Hz 状态触发 FSM 专家**（夹爪宽度触发抬起、无固定等待；300/300 种子成功验证） |
| `fsm_view.py` | 20Hz 原版 FSM v12（v1 数据用） |
| `collect_demos.py` | v1 20Hz 干净示范采集（300 条） |
| `collect_demos_v2.py` | v2 10Hz 干净示范（300 条，81,653 帧） |
| `collect_demos_v2n.py` | 噪声注入示范（600 条，FSM 自动纠正） |
| `collect_demos_v2p.py` / `collect_demos_v2np.py` | 特权位姿版 clean/noise（11 维状态） |
| `collect_recovery_v3b.py` | 策略前缀 + FSM 接管（DAgger 式 recovery 400 条） |
| `retime_demos.py` | v1 重定时（删静止等待段） |
| `to_fluxvla.py` | raw → FluxVLA LeRobot v2.1（`--fps 10`，状态维度动态支持 8/11） |
| `to_lerobot.py` | 旧版 LeRobot 转换（v1） |
| `compute_norm_stats.py` | 契约⑤归一化统计量（维度动态） |
| `check_data.py` / `headless_test.py` | 数据自检 / FSM 无相机验证 |

## 云端 — `code/cloud/`（对应 `/root/vla_rl` 与 `/root/vla_probe`）
- **训练配置**：`pi05_paligemma_nut_insert_lora.py`（v1）、`..._retimed_lora.py`、`..._v2_lora.py`、
  `..._v2_mixed_lora.py`、`..._priv_lora.py`、`...retimed_*40k*`、`_canary_*.py`；生成器 `make_pi05_config.py`
- **评测 / 服务**：`eval_policy.py`（`--priv / --control-freq / --force-steps / 扰动档`）、
  `policy_server.py`（`--adapter/--ckpt/--bf16/--k-samples`）、`pi05_interface.py`、`analyze_eval.py`、`validate_dataset.py`
- **自动脚本**：`post_train_*.sh`（训练后自动快评）、`snapshot_watch_*.sh`（adapter 快照）、
  `run_formal_priv.sh`（D 正式 4×50）、`run_eval_all.sh`、`auto_eval.sh`
- **诊断**：`canary*.py`、`trace_v2.py`、`trace_prefix.py`、`prefix_test*.py`、`prefix_trace.py`、
  `domain_gap.py`、`gtcheck.py`、`replay_gap.py`、`diag_rollout.py`、`check_obs.py`、`cloud_*.py`、`dummy_server.py`
- **RLinf 集成（RL 后训练，单卡 OOM 未启动）**：`nut_insert_env.py`、`nut_insert_adapter.py`、
  `model_pi05_nut_insert.py`、`simulator_nut_insert.py`、`env_nut_insert.yaml`、
  `patch_fluxvla.py`、`patch_rlinf.py`、`test_*.py`

## 流水线顺序
1. **采集**：`collect_demos_v2.py --num 300 --out data/raw_v2`（10Hz，约 34 分钟）
2. **转换 & 统计**：`to_fluxvla.py --raw data/raw_v2 --out data/fluxvla/..._v2 --fps 10`；`compute_norm_stats.py`
3. **配置**：`make_pi05_config.py --stats ... --dataset ... --out 配置.py`
4. **训练**（云端 FluxVLA）：`bash scripts/train.sh configs/pi05/<cfg>.py work_dirs/<run>`
   （单卡 4090：LoRA r=32、bs4×accum2、20k 步 ≈ 6.6h）
5. **评测**：`policy_server.py --adapter ...` + `eval_policy.py --host 127.0.0.1 --port 9999 ...`
6. **诊断 / 扩展**：见 diag 与 RL 集成脚本

> 云端脚本里的路径是 `/root/vla_rl`、`/root/vla_probe`、`/root/FluxVLA` 的布局；
> 把 `code/cloud/` 整个放到 `/root/vla_rl/`（`policy_server.py`、`pi05_interface.py` 放 `/root/vla_probe/`）即与原环境一致。
