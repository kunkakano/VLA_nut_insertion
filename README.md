# π0.5 VLA × 精准插入（robosuite NutAssemblyRound）

**English summary** — A from-scratch reproducible study of using a π0.5 VLA (3.6B) for a
*precision insertion* task (robosuite `NutAssemblyRound`, nut-on-peg, sub-centimetre tolerances)
on a **single 24 GB GPU**. We report a full failure diagnosis of behaviour cloning
(closed-loop drift), a ladder of data-side interventions, and a controlled ablation showing
that feeding the *pose of the nut + handle yaw* into the state doubles success
(**20 % → 40 %**, formal 4×50: 40 / 42 / 12 / 4 % across perturbation levels).
Code, configs, per-trial results and step-by-step reproduction instructions are included.

---

## 一句话

在**单卡 4090 24G、纯仿真**条件下，用 **π0.5（3.6B VLA）** 做"带随机扰动的精准插入"
（螺母套柱）的 **IL 微调 → 失败诊断 → 消融**，并给出可复现的完整链路。

## 结果（同一协议：seed 0、10 Hz、execute_horizon=10、max_steps=900、成功=连续 10 步）

| 模型 | 状态维度 | 无扰动 | 1 cm 扰动 | 2 cm | 3 cm |
|---|---|---|---|---|---|
| v1-retimed（20 Hz） | 8 | 5 % (1/20) | 0/10 | — | — |
| v2 clean（10 Hz） | 8 | 10 % (2/20) | 0/10 | — | — |
| v2 mixed（+噪声+recovery） | 8 | 15 % (3/20) | 10 % (1/10) | — | — |
| A（mixed 续训 40k） | 8 | 20 % (4/20) | 0/10 | — | — |
| **D（+特权位姿，20k fresh）** | **11** | **40 % (20/50)** | **42 % (21/50)** | **12 % (6/50)** | **4 % (2/50)** |

![ladder](assets/figures/results_ladder.png)
![D formal](assets/figures/d_formal_conditions.png)

> D 的 4×50 是正式评测；其余行为 quick 评测（n=20/10）。所有结果在 `results/`（逐 trial JSONL）。

## 为什么这个任务值得做

- 螺母套柱是**毫米级插入**：抓取 yaw 要对准把手、对齐容差 ~6 mm、松手靠重力套柱；
  比 LIBERO/robomimic 的抓放任务难一个数量级。
- 公开结果佐证：Assemble Bench（HUD 2026）中 π0.5 BC 在 4 mm 插入上"30 局个位数"，
  CG-DAgger 救得了 12/16 mm、救不了 4 mm；InDex（2026）裸 π0.5 在 NutAssembly 上 25 %。
  **我们的 5 %→40 % 与这些公开数字同一量级/更好**。

## 仓库结构

```
docs/        设计文档（契约、任务设计、模型接口、微调、RL 方案、消融设计、项目总结、结果清单、部署复现）
code/        本地脚本：采集（FSM v2 专家）/ 转换 / 统计 / 自检 / 环境封装
code/cloud/  云端脚本：π0.5 训练配置、epoch/评测 server、自动 eval、诊断、RLinf 集成
results/     全部评测 JSONL（逐 trial）+ 汇总（含 D 正式 4×50）
data_meta/   归一化契约统计量（v1/v2/v3）与 7 个数据集的 info.json
assets/      结果图
```
每个脚本的用途和流水线顺序见 [`code/README.md`](code/README.md)；
结果文件索引见 [`results/README.md`](results/README.md)；
文档总索引见 [`docs/README.md`](docs/README.md)。

## 从零复现（最短路径）

> 本仓库**不含**模型权重与原始数据（体积原因）。基座模型与训练框架是公开的；
> 我们的 LoRA adapter / 数据集可按第 4 步自行从头生成，或见第 5 步的获取方式。

**1) 环境**（两个）
```bash
# (a) 仿真/采集/评测客户端：Python 3.10 + robosuite 1.4.1 + mujoco 2.3.7 + opencv
conda create -n vla python=3.10 -y && conda activate vla
pip install robosuite==1.4.1 mujoco==2.3.7 opencv-python numpy

# (b) 训练 / policy server：FluxVLA 环境（见其 README）
git clone https://github.com/FluxVLA/FluxVLA
```
**2) 基座模型 π0.5**（来自 FluxVLA 官方 HuggingFace）
```bash
hf download limxdynamics/FluxVLAEngine --include "pi05_base/*" --local-dir ./checkpoints
```
**3) 把本仓库的配置/脚本放到 FluxVLA 的约定位置**
```bash
cp code/cloud/*.py <FluxVLA>/configs/pi05/     # 训练配置 + 生成器
cp code/cloud/policy_server.py code/cloud/pi05_interface.py <FluxVLA>/   # server（或放同一目录）
# 采集/转换脚本放任意目录即可（它们 import 同目录的 task_env / fsm_v2）
```
**4) 从零生成数据（笔记本即可，无需 GPU）**
```bash
MUJOCO_GL=egl python code/collect_demos_v2.py --num 300 --out data/raw_v2   # 10 Hz, ~34 min
pip install pyarrow   # 转换需要
python code/to_fluxvla.py --raw data/raw_v2 --out data/fluxvla/nut_insert_lerobotv2.1_v2 --fps 10
python code/compute_norm_stats.py --raw data/raw_v2 --out data/stats_v2/norm_stats.json --fps 10
python code/make_pi05_config.py --stats data/stats_v2/norm_stats.json \
  --dataset ./datasets/nut_insert_lerobotv2.1_v2 --out configs/pi05/nut_v2.py
```
**5) 训练（GPU ≥24G）与评测**
```bash
cd <FluxVLA>
bash scripts/train.sh configs/pi05/nut_v2.py work_dirs/il_v2      # 20k steps ≈ 6.6 h on 4090
# 起 server + 评测
python policy_server.py --port 9999 --bf16 --config configs/pi05/nut_v2.py \
  --adapter work_dirs/il_v2/adapters/step-020000
MUJOCO_GL=egl python code/eval_policy.py --host 127.0.0.1 --port 9999 \
  --trials 20 --seed 0 --perturb none --out out.jsonl
```
**6) 更多变体**：噪声注入 `collect_demos_v2n.py`（600 条）、recovery `collect_recovery_v3b.py`（策略前缀 + FSM 接管）、
特权位姿 `collect_demos_v2p.py` / `collect_demos_v2np.py`（state 11 维：+螺母 x/y + 把手 yaw）；
D 的评测需 `--priv`。详见 [`docs/08_本地部署与复现.md`](docs/08_本地部署与复现.md)。

## 硬件要求

| 用途 | 要求 |
|---|---|
| 扫描/采集/转换/FSM 验证/评测客户端 | 任意 CPU 多核机器（无需 GPU）；本仓库所有数据可在笔记本 30 min 内重采 |
| LoRA 训练（π0.5, 20k 步） | **单卡 ≥24 GB**（4090 实测 20.3 GB，~6.6 h） |
| policy server（bf16） | ≥8 GB GPU（实测 7.2 GB） |

## 关键发现

1. **纯视觉 BC 的主因是闭环漂移**：trace 显示按"时间表"执行（夹爪在对的时刻闭合）但空间跟踪漂移
   （|dq| 0.01→0.7 rad / 60 步），约 75 % 的 trial 在夹取前就漂走；teacher-forced canary 显示示教帧误差很小（~0.009）。
2. **数据侧六次干预**（20→10 Hz、去隐藏计时器、噪声注入、recovery、续训、不同 epoch）只把无扰动从 5 % 抬到 20 %，
   且成功 trial 集合逐次洗牌 → 单帧 BC 的稳定性天花板。
3. **只用状态信息**（螺母 xy + 把手 yaw，其余全不动）→ **20 %→40 %**，夹取前失败 15/20→7/20：
   感知约一半的瓶颈，剩下一半是控制/闭环。
4. **扰动断崖**：1 cm 不掉点（42 %），2 cm→12 %，3 cm→4 %；≥2 cm 时失败模式从 never_lifted 变为
   not_near_peg（螺母被瞬移出夹爪 + 无法重新对齐）。
5. 我们的评测是**闭环 + 未见摆放 + 扰动档**；比多数论文的同分布评测更严。

## 已知限制 / TODO

- 纯视觉 BC 停在 ~20 %；进一档需要特权位姿（已做）或 RL / 更强感知；
- 扰动 ≥2 cm 下几乎全败；失败来自"夹爪被瞬移打碎 + 重对齐"；
- 未完成：Square（7 mm 间隙）对照 + CG-DAgger、小模型 state-RL 基线（笔记本 CPU 可跑）、
  11 维 + recovery 的 2×2 补格、多卡 π0.5 RL（RLinf 集成已就绪，单卡 OOM）。

## 相关工作（对表）

- **Assemble Bench** (HUD, 2026) — π0.5 BC 在 4 mm 插入"个位数"；CG-DAgger 救 12/16 mm 不救 4 mm；VLA-RL（PA-RL/PLD）训不动
- **InDex** (arXiv 2606.12109) — 裸 π0.5 在 NutAssembly 上 25 %
- **ACT** (RSS 2023) — 真实 NutAssembly ~72 %（人类遥操 + 状态 + 时序集成）
- **Diffusion Policy** — 状态版 Square 类任务 ~90 %+
- **HG-DAgger** (arXiv 1810.02890) — CG-DAgger 的原型

## 引用

如引用本仓库，请注明 *π0.5 VLA precision-insertion study (robosuite NutAssemblyRound)* 及仓库地址。
