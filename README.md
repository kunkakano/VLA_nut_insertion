# π0.5 VLA × 精准插入（robosuite NutAssemblyRound）

*English summary: a from-scratch reproducible study of fine-tuning a π0.5 vision-language-action
model (3.6B) on a precision insertion task — fitting a nut onto a peg in robosuite's
`NutAssemblyRound` — on a single 24 GB GPU. Pure-vision behaviour cloning plateaus at ~20%
success; adding the nut's x/y position and the handle yaw to the observation state (8-D → 11-D)
doubles the success rate to 40% (formal 4 × 50 trials: 40% / 42% / 12% / 4% across perturbation
levels). The repository contains the full pipeline: scripted expert, data collection, conversions,
training configs, evaluation server/client, per-trial results, diagnosis scripts and a step-by-step
reproduction guide.*

![summary](assets/figures/summary.png)

---

## 0. 记号与协议（全文统一）

**模型运行**（编号在全文、`results/`、`docs/` 中统一使用）

| 记号 | 运行目录（内部名） | 一句话 |
|---|---|---|
| M0 | `il_baseline` | 20 Hz 原始数据基线 |
| M1 | `il_retimed` | 20 Hz + 删除静止等待段（重定时） |
| M2 | `il_v2` | **10 Hz** + 状态触发 FSM 数据 |
| M3 | `il_v2_mixed` | M2 + 噪声注入 + 策略接管数据 |
| M4 | `il_v2_mixed2` | M3 继续训练到 40k 步 |
| **M5** | `il_v2_priv` | **状态加入 螺母 x/y + 把手 yaw（11 维）** |

**数据集**（与 `code/` 中采集脚本、`data_meta/` 中 `info_*.json` 对应）

| 记号 | 内容 | 条数 | 帧数 | 控制频率 | 状态维度 |
|---|---|---|---|---|---|
| D1 | v1 原始 FSM 示教 | 300 | 210,948 | 20 Hz | 8-D |
| D2 | D1 删除静止等待段（重定时） | 300 | 172,752 | 20 Hz | 8-D |
| D3 | v2 干净示教（10 Hz FSM） | 300 | 81,653 | 10 Hz | 8-D |
| D4 | D3 + 动作噪声注入 | 600 | 140,611 | 10 Hz | 8-D |
| D5 | 策略前缀 + FSM 接管（recovery） | 400 | 103,265 | 10 Hz | 8-D |
| D6 | 位姿版干净示教 | 300 | 81,653 | 10 Hz | **11-D** |
| D7 | 位姿版噪声注入 | 600 | 140,611 | 10 Hz | **11-D** |

**状态维度**：**S8** = 7 个关节角 + 夹爪宽度（8 维）；**S11** = S8 + 螺母 x、y + 把手 yaw（11 维）。
**扰动档**：**P0** = 无扰动；**P1** = 平移 1 cm；**P2** = 平移 2 cm；**P3** = 平移 3 cm。
**评测规模**：**quick** = n = 20（无扰动）或 n = 10（扰动）；**formal** = 每个条件 n = 50。

**统一评测协议**（除特别说明外全文一致）
- `seed = 0`；`trial i` 的初始摆放由 `np.random.seed(seed * 10000 + i)` 决定；成功后**连续 10 步**判定成立才算成功。
- 控制频率 `10 Hz`（D1/D2 的数据为 20 Hz）；每次查询模型后执行其输出的前 `eh = 10` 步，再重新观测（receding horizon）。
- 单 trial 上限 `max_steps = 900`。
- 扰动注入时机：螺母第一次被抬到 **z > 0.95 m** 时，**一次性**把螺母平移 `r`（P1/P2/P3 = 1/2/3 cm），方向由该 trial 的随机数决定。
- 成功判定：`env._check_success()`（螺母套在 peg 上、螺母高度低于桌面 + 5 cm、夹爪已离开螺母）。

**失败分类**（JSONL 字段 + `analyze_eval.py` 的归类）
| 名称 | 含义 |
|---|---|
| `success` | 成功 |
| `never_lifted` | 螺母从未被抬到 z > 0.95 m（抓取/抬起前失败） |
| `not_near_peg` | 抬起过，但从未进入 peg 5 cm 范围（搬运/对齐失败） |
| `stuck_high` | 结束时螺母 z > 0.86 m（未落到桌面） |
| `at_peg_not_seated` | 到达 peg 附近但未坐入 |

---

## 1. 结果一览

统一协议如 §0（seed 0、10 Hz、eh = 10、max_steps = 900）。

| 运行 | 数据 | 状态 | 训练步数 | 无扰动（P0） | 1 cm（P1） | 2 cm（P2） | 3 cm（P3） |
|---|---|---|---|---|---|---|---|
| M0 | D1 | S8 | 20k | 0% | — | — | — |
| M1 | D2 | S8 | 20k | 5% (1/20) | 0% (0/10) | — | — |
| M2 | D3 | S8 | 20k | 10% (2/20) | 0% (0/10) | — | — |
| M3 | D3 + D4 + D5 | S8 | 20k | 15% (3/20) | 10% (1/10) | — | — |
| M4 | D3 + D4 + D5 | S8 | 40k | 20% (4/20) | 0% (0/10) | — | — |
| **M5** | **D6 + D7** | **S11** | **20k** | **40% (20/50)** | **42% (21/50)** | **12% (6/50)** | **4% (2/50)** |

- M0–M4：quick 评测（n = 20；M1–M4 另有 n = 10 的扰动 quick）。M0 为 8 个 checkpoint × 10 局（共 80 局 none）。
- **M5：formal 4 × 50**（每条件 n = 50），见下表；M5 另有 quick 结果（P0 8/20 = 40%，P1 2/10 = 20%），与 formal 一致。
- 全部逐 trial JSONL 在 `results/`；目录索引见 [`results/README.md`](results/README.md)。

**M5 正式 4 × 50（可引用基线）**

| 条件 | 成功 | 失败分解 |
|---|---|---|
| P0 无扰动 | **20/50 = 40%** | `never_lifted` 24、`not_near_peg` 5、`stuck_high` 1 |
| P1 1 cm | **21/50 = 42%** | `never_lifted` 19、`not_near_peg` 6、`stuck_high` 4 |
| P2 2 cm | **6/50 = 12%** | `not_near_peg` 22、`never_lifted` 21、`at_peg_not_seated` 1 |
| P3 3 cm | **2/50 = 4%** | `not_near_peg` 29、`never_lifted` 19 |

---

## 2. 项目做了什么（方法）

| 部分 | 内容 |
|---|---|
| 任务 | robosuite `NutAssemblyRound`（螺母套柱，nut-on-peg），Panda，`OSC_POSE`，10 Hz |
| 观测 | 双视角 RGB 224×224（`agentview` + `wrist`，竖直翻转至自然方向）+ 状态 S8 / S11；语言指令 `insert the nut onto the peg` |
| 动作 | 7 维 OSC 增量 `[dx, dy, dz, dax, day, daz, grip]`，其中 `dax`/`day` 恒为 0；grip：−1 张开 / +1 闭合 |
| 专家 | FSM v2 脚本专家（读仿真真值位姿；夹爪宽度触发抬起；**300/300 个随机种子成功**） |
| 数据 | D1–D7：干净、重定时、噪声注入、策略接管、位姿版（见 §0 表） |
| 模型 | π0.5（`pi05_base`，3.6B）；LoRA r = 32（可训练参数 72.7 M ≈ 1.97%）；动作块 `H = 50`；flow matching；`loss_action_dim = 32` |
| 训练 | 单卡 4090 24 GB：pbs = 4 × accum = 2（有效 batch 8）、lr 5e-5、warmup 3%、AdamW、bf16 主干 + fp32 LoRA/投影层、梯度检查点；20k 步 ≈ 6.6 h（显存 20.3 GB） |
| 评测 | `policy_server.py`（base + LoRA adapter，bf16，7.2 GB 显存）+ `eval_policy.py`（10 Hz、eh = 10、max 900、扰动 P0–P3） |
| 诊断 | 闭环 trace、teacher-forced canary、6 组对照（eh = 5/50、K = 4 采样平均、固定噪声种子、hold-extend、同域渲染） |

**训练流程一句话**：脚本专家采 D3 → 转 FluxVLA 的 LeRobot v2.1 格式 → LoRA 微调 π0.5 →
起 policy server → 评测客户端在仿真里闭环跑 `eval_policy.py`。

```mermaid
flowchart LR
  A["FSM v2 脚本专家"] -->|采集| B["D3: 300 条干净示教 (10 Hz)"]
  B -->|to_fluxvla| C["FluxVLA LeRobot v2.1 数据集"]
  C -->|LoRA 微调 20k 步| M2["M2 / M3 / M4 / M5"]
  F["噪声 D4 / 接管 D5 / 位姿 D6+D7"] --> M2
  M2 --> E["policy server + eval client (P0-P3)"]
  E --> R["results/*.jsonl"]
```

## 3. 关键发现

1. **失败主因是闭环漂移**（不是数据格式、不是渲染域、不是起手动作）。
   - teacher-forced canary：示教帧上动作误差很小（MAE ≈ 0.009，单位 = raw 动作空间）；
   - 闭环 trace：执行约 60 步后，关节偏差从 0.01 rad 涨到 0.7 rad；夹爪在“对的时间、错的位置”闭合；
   - 约 75% 的 trial 在夹取前就漂走（`never_lifted`），且模型在偏离示教流形时输出错误动作。
2. **数据侧修不动主墙**：改控制频率（20 → 10 Hz）、去掉隐藏计时器、加噪声、加接管数据、加训练量（20k → 40k），
   五轮下来无扰动只从 5% 涨到 20%；成功 trial 集合逐轮洗牌（同一能力水平的随机抽样）。
3. **给位姿就能翻倍**：仅把 螺母 x/y + 把手 yaw 加入状态（S8 → S11，其余全不动），
   无扰动 20% → **40%**，`never_lifted` 从 15/20 降到 7/20（quick）。感知约占一半瓶颈，另一半仍是控制闭环。
4. **扰动有断崖**：P1（1 cm）不掉点（42% ≈ 40%），P2（2 cm）→ 12%，P3（3 cm）→ 4%；
   ≥ 2 cm 时失败模式从 `never_lifted` 变成 `not_near_peg`（螺母被瞬移出夹爪，之后无法重新对齐/搬运）。
5. **到 peg 附近之后的插入是稳的**：M5 的 quick 里 8 个到达 peg 的 trial 全部成功（`min_peg_dist` ≤ 0.002 m，末态 z = 0.83 m）。
6. 评测是**闭环 + 未见摆放 + 扰动档**，比多数论文的同分布评测更严格。

## 4. 消融视角

| | 无 recovery 数据 | 有 recovery 数据（D5） |
|---|---|---|
| S8（纯视觉） | M2（D3，10%） | M3/M4（D3+D4+D5，15%–20%） |
| S11（+位姿） | **M5（D6+D7，40%）** | 未跑（future work） |

> M4 与 M5 之间同时变了“位姿 vs recovery”和“训练量”（8-D 续训 40k vs 11-D fresh 20k），
> 所以这是**方向性证据**（M5 用更少训练与数据反超一倍），不是严格单变量消融。
> 同样，M5 与 M3 不是同一数据配方（M5 无 recovery）；其意义是“位姿的边际收益 >> recovery 的边际收益”。

**扰动梯度**（M5 formal，n = 50）：P0 40% → P1 42% → P2 12% → P3 4%。
**轨迹数**：quick 每个 20 trial（M0 为 80），formal 每个 50 trial；扰动方向每 trial 随机。

## 5. 从零复现

> 本仓库**不含**模型权重与原始数据（体积原因）。基座模型与训练框架是公开的；
> 本项目的 LoRA adapter / 数据集可按第 4 步从头生成；也可从本地备份恢复（见 `docs/08_本地部署与复现.md`）。

### 5.1 环境
```bash
# (a) 仿真 / 采集 / 评测客户端：Python 3.10
conda create -n vla python=3.10 -y && conda activate vla
pip install robosuite==1.4.1 mujoco==2.3.7 opencv-python numpy

# (b) 训练 / policy server：FluxVLA 环境（按其 README）
git clone https://github.com/FluxVLA/FluxVLA
```

### 5.2 基座模型 π0.5（官方 HuggingFace）
```bash
hf download limxdynamics/FluxVLAEngine --include "pi05_base/*" --local-dir ./checkpoints
```

### 5.3 放代码
```bash
# 训练配置 → FluxVLA/configs/pi05/
cp code/cloud/pi05_paligemma_*.py <FluxVLA>/configs/pi05/
# server 与评测脚本（policy_server.py、pi05_interface.py、eval_policy.py、analyze_eval.py）→ 同一个目录
mkdir -p <dir>/ && cp code/cloud/policy_server.py code/cloud/pi05_interface.py \
  code/cloud/eval_policy.py code/cloud/analyze_eval.py <dir>/
# 采集 / 转换 / 统计脚本：与 code/task_env.py、code/fsm_v2.py 放同一目录即可
```

### 5.4 生成数据（CPU 即可，无需 GPU）
```bash
# D3：300 条干净示教（≈34 min）
MUJOCO_GL=egl python code/collect_demos_v2.py --num 300 --out data/raw_v2
# 转换 → FluxVLA LeRobot v2.1 + 统计量（转换需 pyarrow）
python code/to_fluxvla.py --raw data/raw_v2 --out data/fluxvla/nut_insert_lerobotv2.1_v2 --fps 10
python code/compute_norm_stats.py --raw data/raw_v2 --out data/stats_v2/norm_stats.json --fps 10
# 生成训练配置
python code/make_pi05_config.py --stats data/stats_v2/norm_stats.json \
  --dataset ./datasets/nut_insert_lerobotv2.1_v2 --out configs/pi05/nut_v2.py
```
变体：`collect_demos_v2n.py`（D4，噪声，600 条）、`collect_recovery_v3b.py`（D5，策略前缀 + FSM 接管）、
`collect_demos_v2p.py` / `collect_demos_v2np.py`（D6/D7，位姿版，11 维状态）。

### 5.5 训练（GPU ≥ 24 GB）
```bash
cd <FluxVLA>
bash scripts/train.sh configs/pi05/nut_v2.py work_dirs/il_v2     # 20k 步 ≈ 6.6 h（4090）
# 其他运行同理：M0/M1 用 20 Hz 的配置；M3 用三数据集混合配置；M5 用 priv 配置
```

### 5.6 起 server + 评测
```bash
python policy_server.py --port 9999 --bf16 \
  --config configs/pi05/nut_v2.py --adapter work_dirs/il_v2/adapters/step-020000
cd <dir> && MUJOCO_GL=egl python eval_policy.py --host 127.0.0.1 --port 9999 \
  --trials 20 --seed 0 --perturb none --out out.jsonl
# M5 需加 --priv；扰动档：--perturb shift-light / shift-medium / shift-heavy
# 注意：eval_policy.py 同目录需要 task_env.py（来自 code/）
```

完整步骤、目录约定与排错见 [`docs/08_本地部署与复现.md`](docs/08_本地部署与复现.md)；
运行 ↔ 配置 ↔ 数据集 ↔ 结果 对照见 [`docs/07_结果与文件清单.md`](docs/07_结果与文件清单.md)。

## 6. 硬件与成本

| 用途 | 最低要求 | 实测 |
|---|---|---|
| 采集 / 转换 / FSM 验证 / 评测客户端 | 任意多核 CPU | 采集 300 条约 34 min |
| LoRA 训练（20k 步） | 单卡 ≥ 24 GB GPU | 4090：20.3 GB，≈6.6 h |
| policy server（bf16） | ≥ 8 GB 显存 | 7.2 GB |

## 7. 目录

```
README.md        本页
docs/            设计文档 00–08（契约、任务、模型接口、微调、RL 方案、消融、总结、结果清单、部署复现）
code/            本地脚本：环境封装、FSM 专家、采集器、转换、统计、自检
code/cloud/      云端脚本：π0.5 训练配置、policy server、评测、自动评测、诊断、RLinf 集成
results/         全部评测 JSONL（逐 trial）与汇总（含 M5 正式 4×50）
data_meta/       归一化统计量 v1/v2/v3 与 7 个数据集的 info.json
assets/figures/  结果图
```
每个脚本的用途见 [`code/README.md`](code/README.md)；文档索引见 [`docs/README.md`](docs/README.md)。

## 8. 已知限制

- 纯视觉（S8）BC 停在 ~20%；M5（S11）的失败约一半是感知、一半是闭环控制。
- 扰动 ≥ 2 cm 几乎全败：夹爪被瞬移打碎 + 无法重新对齐/搬运。
- 未做：Square（7 mm 间隙）对照 + CG-DAgger、小模型状态 RL 基线（笔记本 CPU）、
  S11 + D5 的 2×2 补格、多卡 π0.5 RL（RLinf 集成已就绪但单卡 OOM）。

## 9. 相关工作（对表）

- **Assemble Bench**（HUD，2026）：π0.5 BC 在 4 mm 插入上“30 局个位数”；CG-DAgger 救得了 12/16 mm、救不了 4 mm；VLA-RL（PA-RL / PLD）训不动。
- **InDex**（arXiv 2606.12109）：裸 π0.5 在 NutAssembly 上 25%。
- **ACT**（RSS 2023）：真实 NutAssembly 约 72%（人类遥操 + 状态 + 时序集成）。
- **Diffusion Policy**：状态版 Square 类任务约 90%+。
- **LIBERO-PRO**（arXiv 2510.03827）：LIBERO 评测偏向记忆。
- **HG-DAgger**（arXiv 1810.02890）：CG-DAgger 的原型。
