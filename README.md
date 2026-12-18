# π0.5 VLA × 精准插入（robosuite NutAssemblyRound）

*English summary: a from-scratch reproducible study of fine-tuning a π0.5 VLA (3.6B) on a
precision insertion task (nut-on-peg) with a single 24 GB GPU. Pure-vision behaviour cloning
plateaus at ~20 % success; adding the nut's x/y position and handle yaw to the state (8-D → 11-D)
doubles it to 40 % (formal 4 × 50: 40 / 42 / 12 / 4 % across perturbation levels).*

![summary](assets/figures/summary.png)

## 结果一览

同一协议：seed 0、10 Hz、execute_horizon=10、max_steps=900、成功 = 连续 10 步成功判定成立。

| 运行 | 相对上一版的变化 | 状态 | 训练步数 | 无扰动 | 1 cm | 2 cm | 3 cm |
|---|---|---|---|---|---|---|---|
| M0 | 20 Hz 原始数据（基线） | 8-D | 20k | 0 % | — | — | — |
| M1 | 20 Hz + 删除静止等待 | 8-D | 20k | 5 % | 0 % | — | — |
| M2 | **10 Hz** + 状态触发 FSM 数据 | 8-D | 20k | 10 % | 0 % | — | — |
| M3 | M2 + 噪声注入 + 策略接管数据 | 8-D | 20k | 15 % | 10 % | — | — |
| M4 | M3 继续训练到 40k 步 | 8-D | 40k | 20 % | 0 % | — | — |
| **M5** | **状态加入 螺母 x/y + 把手 yaw** | **11-D** | 20k | **40 %** | **42 %** | **12 %** | **4 %** |

- M0–M4 为 quick 评测（n = 20；M0 为 8 个 checkpoint × 10 局 none，共 80 局）；**M5 为正式 4 × 50**（每个条件 n = 50）。
- 全部结果在 `results/`（逐 trial JSONL），目录索引见 `results/README.md`。

## 关键发现

1. **失败主因是闭环漂移**：模型在示教帧上的动作误差很小（teacher-forced MAE ≈ 0.009），
   但闭环执行 60 步内关节偏差从 0.01 rad 涨到 0.7 rad——夹爪在"对的时间、错的位置"闭合，
   ~75 % 的 trial 在夹取前就漂走。
2. **数据侧修不动主墙**：改频率（20→10 Hz）、去掉隐藏计时器、加噪声、加接管数据、加训练量，
   五轮下来无扰动只从 5 % 涨到 20 %，且成功 trial 集合逐轮洗牌。
3. **状态里给位姿就能翻倍**：只把螺母 x/y 和把手 yaw 加入状态（8-D → 11-D，其余全不动），
   无扰动 20 % → **40 %**，夹取前失败 15/20 → 7/20。感知约占一半瓶颈，另一半仍是控制闭环。
4. **扰动有断崖**：1 cm 不掉点（42 % ≈ 无扰动），2 cm → 12 %，3 cm → 4 %；
   ≥ 2 cm 时失败模式从"夹不到"变成"抬起来但带不回 peg 附近"（螺母被瞬移出夹爪）。
5. 评测是**闭环 + 未见摆放 + 扰动档**，比多数论文的同分布评测更严格。

## 项目做了什么

| 部分 | 内容 |
|---|---|
| 任务 | robosuite `NutAssemblyRound`（螺母套柱），Panda，OSC_POSE，10 Hz，双相机 224×224 |
| 数据 | 300 条 FSM 专家示教（10 Hz，8.2 万帧）+ 600 条噪声注入 + 400 条"策略跑偏 + 专家接管"；位姿版另采 300 + 600 条（11-D 状态） |
| 模型 | π0.5（`pi05_base`，3.6B），LoRA r=32（可训练 2 %），20k 步 ≈ 6.6 h / 单卡 4090 |
| 诊断 | 闭环 trace、teacher-forced canary、6 个诊断实验（eh、噪声平均、渲染域等） |
| 消融 | 8-D vs 11-D、clean vs 增强数据、20k vs 40k、扰动 4 档 |

## 目录

```
README.md        本页
docs/            设计文档 00–08；索引见 docs/README.md
code/            本地脚本：环境封装、FSM 专家、采集、转换、统计
code/cloud/      云端脚本：π0.5 训练配置、policy server、评测、自动评测、诊断、RLinf 集成
results/         全部评测 JSONL（逐 trial）与汇总；索引见 results/README.md
data_meta/       归一化统计量（v1/v2/v3）与 7 个数据集的 info.json
assets/figures/  结果图
```
每个脚本的用途见 `code/README.md`。

## 从零复现（最短路径）

> 权重与原始数据不入库（体积）。基座模型与训练框架是公开的；本项目的 LoRA adapter / 数据集
> 可按下面第 4 步从零生成。

1. **环境**：仿真/采集/评测客户端用 Python 3.10 + `robosuite==1.4.1` + `mujoco==2.3.7` + `opencv-python`；
   训练与 policy server 用 FluxVLA 环境（`git clone https://github.com/FluxVLA/FluxVLA`）。
2. **基座模型**（官方 HuggingFace）：
   `hf download limxdynamics/FluxVLAEngine --include "pi05_base/*" --local-dir ./checkpoints`
3. **放代码**：把 `code/cloud/` 的配置与脚本拷到 FluxVLA 的约定位置（见 `docs/08_本地部署与复现.md`）。
4. **生成数据（CPU 即可）**：
   ```bash
   MUJOCO_GL=egl python code/collect_demos_v2.py --num 300 --out data/raw_v2
   python code/to_fluxvla.py --raw data/raw_v2 --out data/fluxvla/nut_insert_lerobotv2.1_v2 --fps 10
   python code/compute_norm_stats.py --raw data/raw_v2 --out data/stats_v2/norm_stats.json --fps 10
   python code/make_pi05_config.py --stats data/stats_v2/norm_stats.json \
     --dataset ./datasets/nut_insert_lerobotv2.1_v2 --out configs/pi05/nut_v2.py
   ```
5. **训练与评测**：
   ```bash
   cd <FluxVLA>
   bash scripts/train.sh configs/pi05/nut_v2.py work_dirs/il_v2      # 20k 步 ≈ 6.6 h（24 GB GPU）
   python policy_server.py --port 9999 --bf16 --config configs/pi05/nut_v2.py \
     --adapter work_dirs/il_v2/adapters/step-020000
   MUJOCO_GL=egl python code/eval_policy.py --host 127.0.0.1 --port 9999 \
     --trials 20 --seed 0 --perturb none --out out.jsonl
   ```
6. **更多变体**：噪声注入 `collect_demos_v2n.py`、策略接管 `collect_recovery_v3b.py`、
   位姿版 `collect_demos_v2p.py` / `collect_demos_v2np.py`（评测时加 `--priv`）。

完整步骤见 `docs/08_本地部署与复现.md`；运行名 ↔ 目录/配置对照见 `docs/07_结果与文件清单.md`。

## 硬件

| 用途 | 最低 |
|---|---|
| 采集 / 转换 / FSM 验证 / 评测客户端 | 任意多核 CPU（采集 300 条约 30 min） |
| LoRA 训练（20k 步） | 单卡 ≥ 24 GB（4090 实测 20.3 GB，约 6.6 h） |
| policy server（bf16） | ≥ 8 GB 显存 |

## 已知限制

- 纯视觉 BC 停在 ~20 %；M5 的失败约一半是感知、一半是闭环控制。
- 扰动 ≥ 2 cm 几乎全败（夹爪被瞬移打碎 + 无法重新对齐）。
- 未做：Square（7 mm 间隙）对照 + CG-DAgger、小模型状态 RL、多卡 π0.5 RL（RLinf 集成已就绪但单卡 OOM）。

## 相关工作

- **Assemble Bench**（HUD，2026）：π0.5 BC 在 4 mm 插入上"30 局个位数"；CG-DAgger 救得了 12/16 mm、救不了 4 mm；VLA-RL（PA-RL / PLD）训不动。
- **InDex**（arXiv 2606.12109）：裸 π0.5 在 NutAssembly 上 25 %。
- **ACT**（RSS 2023）：真实 NutAssembly 约 72 %（人类遥操 + 状态 + 时序集成）。
- **Diffusion Policy**：状态版 Square 类任务约 90 %+。
- **HG-DAgger**（arXiv 1810.02890）：CG-DAgger 的原型。
