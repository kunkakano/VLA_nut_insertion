#!/usr/bin/env bash
# 训练结束后自动：保存点 sweep（none×10 + light×5）→ 最终 4 条件 × 50 trial → RL pilot（45min 超时）
set -o pipefail
OUT=/root/vla_eval
SWEEP=$OUT/sweep
mkdir -p "$OUT" "$SWEEP" "$OUT/il20k"
exec >> "$OUT/post_train.log" 2>&1
echo "[post] start $(date)"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate fluxvla
cd /root/FluxVLA

stop_servers () {
  for p in $(pgrep -f 'vla_probe/policy[_]server' || true); do kill "$p" 2>/dev/null || true; done
  sleep 2
}
wait_ready () {
  local log=$1
  for i in $(seq 1 45); do
    if grep -q 'listening' "$log" 2>/dev/null; then return 0; fi
    if grep -q 'Traceback' "$log" 2>/dev/null; then return 1; fi
    sleep 10
  done
  return 1
}
start_server_ckpt () {  # $1 ckpt, $2 log
  stop_servers
  setsid bash -c "exec python /root/vla_probe/policy_server.py --port 9999 --bf16 --ckpt '$1'" > "$2" 2>&1 < /dev/null &
  wait_ready "$2" && return 0
  echo "[post] bf16 ckpt server failed, fallback fp32"; tail -15 "$2"
  stop_servers
  setsid bash -c "exec python /root/vla_probe/policy_server.py --port 9999 --ckpt '$1'" > "$2" 2>&1 < /dev/null &
  wait_ready "$2"
}
start_server_adapter () {  # $1 adapter dir, $2 log
  stop_servers
  setsid bash -c "exec python /root/vla_probe/policy_server.py --port 9999 --bf16 --adapter '$1'" > "$2" 2>&1 < /dev/null &
  wait_ready "$2"
}

# ---------- 1) wait for training ----------
for i in $(seq 1 720); do
  if ! pgrep -f 'scripts/train[.]py' >/dev/null; then break; fi
  sleep 60
done
sleep 30
if pgrep -f 'scripts/train[.]py' >/dev/null; then echo "[post] training still running after 12h, abort"; exit 1; fi
echo "[post] training finished $(date)"
tail -c 3000 /root/train_il_resume2.log | tr '\r' '\n' | grep 'Global Step' | tail -2
# wait for 20000 checkpoint (symlink update can lag)
for i in $(seq 1 60); do
  link=$(readlink work_dirs/il_baseline/checkpoints/latest-checkpoint.pt || true)
  case "$link" in *step-020000*) break;; esac
  sleep 10
done
CKPT=$(readlink -f work_dirs/il_baseline/checkpoints/latest-checkpoint.pt || true)
if [ ! -f "$CKPT" ]; then echo "[post] no checkpoint"; exit 1; fi
echo "[post] final checkpoint=$CKPT"
ls -d work_dirs/il_baseline/adapters/step-* 2>/dev/null | sort

export MUJOCO_GL=egl

# ---------- 2) checkpoint sweep ----------
for ad in $(ls -d work_dirs/il_baseline/adapters/step-* 2>/dev/null | sort); do
  step=$(basename "$ad")
  if [ "$step" = "step-020000" ]; then continue; fi
  echo "[post] sweep $step start $(date)"
  if ! start_server_adapter "$ad" "$SWEEP/server_${step}.log"; then
    echo "[post] sweep $step server failed"; tail -10 "$SWEEP/server_${step}.log"; continue
  fi
  python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 \
    --trials 10 --seed 0 --perturb none --out "$SWEEP/${step}_none.jsonl"
  python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 \
    --trials 5 --seed 0 --perturb shift-light --out "$SWEEP/${step}_shift-light.jsonl"
  python /root/vla_rl/analyze_eval.py "$SWEEP/${step}_*.jsonl"
  stop_servers
done
python /root/vla_rl/analyze_eval.py "$SWEEP/*.jsonl" > "$OUT/sweep_results.txt" 2>&1
echo "[post] sweep done $(date)"; cat "$OUT/sweep_results.txt"

# ---------- 3) final checkpoint: quick eval, then conditional formal eval ----------
echo "[post] final eval start $(date)"
if ! start_server_ckpt "$CKPT" "$OUT/il20k/policy_server.log"; then
  echo "[post] final server failed"; tail -20 "$OUT/il20k/policy_server.log"; exit 1
fi
grep -E '\[server\] (loaded|cast|listening|state_dict)' "$OUT/il20k/policy_server.log"
python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 \
  --trials 10 --seed 0 --perturb none --out "$SWEEP/step-020000_none.jsonl"
python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 \
  --trials 5 --seed 0 --perturb shift-light --out "$SWEEP/step-020000_shift-light.jsonl"
python /root/vla_rl/analyze_eval.py "$SWEEP/step-020000_*.jsonl"
NOK=$(python -c "import json;print(sum(bool(json.loads(l)['success']) for l in open('$SWEEP/step-020000_none.jsonl')))")
echo "[post] final 20k clean success $NOK / 10"
if [ "$NOK" -ge 1 ]; then
  echo "[post] running formal 4x50 eval"
  for cond in none shift-light shift-medium shift-heavy; do
    echo "[post] formal $cond start $(date)"
    python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 \
      --trials 50 --seed 0 --perturb "$cond" --out "$OUT/il20k/il_${cond}.jsonl"
    python /root/vla_rl/analyze_eval.py "$OUT/il20k/il_${cond}.jsonl"
  done
  python /root/vla_rl/analyze_eval.py "$OUT/il20k/il_*.jsonl" > "$OUT/il20k/results.txt" 2>&1
  stop_servers
  echo "[post] formal eval done $(date)"; cat "$OUT/il20k/results.txt"
else
  echo "[post] final 20k has 0/10 clean success -> skip formal 4x50 (under-trained)"
  stop_servers
fi

# ---------- 4) guarded RL pilot ----------
echo "[post] RL pilot start $(date)"
timeout 2700 env MUJOCO_GL=egl WANDB_MODE=disabled python scripts/rl_train.py \
  model=pi05_nut_insert simulator=nut_insert \
  actor.model.model_path="$CKPT" \
  runner.max_steps=2 runner.save_interval=100 \
  actor.micro_batch_size=1 actor.global_batch_size=16 \
  runner.logger.experiment_name=nut_insert_pilot > "$OUT/rl_pilot.log" 2>&1
echo "[post] RL pilot exit=$? $(date)"
tail -40 "$OUT/rl_pilot.log"
echo "[post] all done $(date)"
