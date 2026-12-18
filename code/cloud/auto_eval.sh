#!/usr/bin/env bash
# 无人值守：等 IL 训练结束 → 起 policy server（bf16，失败回退 fp32）→ 按 05 协议跑 4 条件 × 50 trial。
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate fluxvla
cd /root/FluxVLA
OUT=/root/vla_eval/il20k
mkdir -p "$OUT"
exec >> "$OUT/run.log" 2>&1
echo "[auto_eval] start $(date)"

# 1) wait for training to finish (max 12h)
for i in $(seq 1 720); do
  if ! pgrep -f 'scripts/train[.]py' >/dev/null; then break; fi
  sleep 60
done
sleep 15
if pgrep -f 'scripts/train[.]py' >/dev/null; then
  echo "[auto_eval] training still running after 12h, abort"; exit 1
fi
tail -c 3000 /root/train_il_resume.log | tr '\r' '\n' | grep 'Global Step' | tail -2
CKPT=$(readlink -f work_dirs/il_baseline/checkpoints/latest-checkpoint.pt || true)
if [ ! -f "$CKPT" ]; then echo "[auto_eval] no checkpoint"; exit 1; fi
echo "[auto_eval] checkpoint=$CKPT $(du -h "$CKPT" | cut -f1)"

# 2) stop stale servers, start bf16 server
for p in $(pgrep -f 'vla_probe/policy[_]server' || true); do kill "$p" || true; done
sleep 3
start_server () {
  local extra="$1"
  python /root/vla_probe/policy_server.py --port 9999 $extra --ckpt "$CKPT" \
      > "$OUT/policy_server.log" 2>&1 < /dev/null &
  echo $! > "$OUT/policy_server.pid"
  for i in $(seq 1 40); do
    if grep -q 'listening' "$OUT/policy_server.log"; then return 0; fi
    if grep -q 'Traceback' "$OUT/policy_server.log"; then return 1; fi
    sleep 10
  done
  return 1
}
setsid bash -c "exec python /root/vla_probe/policy_server.py --port 9999 --bf16 --ckpt '$CKPT'" \
    > "$OUT/policy_server.log" 2>&1 < /dev/null &
for i in $(seq 1 40); do
  if grep -q 'listening' "$OUT/policy_server.log"; then break; fi
  if grep -q 'Traceback' "$OUT/policy_server.log"; then break; fi
  sleep 10
done
if grep -q 'Traceback' "$OUT/policy_server.log" || ! grep -q 'listening' "$OUT/policy_server.log"; then
  echo "[auto_eval] bf16 server failed, fallback fp32"
  tail -20 "$OUT/policy_server.log"
  for p in $(pgrep -f 'vla_probe/policy[_]server' || true); do kill "$p" || true; done
  sleep 2
  setsid bash -c "exec python /root/vla_probe/policy_server.py --port 9999 --ckpt '$CKPT'" \
      > "$OUT/policy_server.log" 2>&1 < /dev/null &
  for i in $(seq 1 40); do
    if grep -q 'listening' "$OUT/policy_server.log"; then break; fi
    sleep 10
  done
fi
grep -q 'listening' "$OUT/policy_server.log" || { echo "[auto_eval] server not ready"; tail -30 "$OUT/policy_server.log"; exit 1; }
grep -E '\[server\] (loaded|cast|listening)' "$OUT/policy_server.log"

# 3) smoke test
export MUJOCO_GL=egl
python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 --trials 1 \
  --max-steps 60 --execute-horizon 10 --env-horizon 200 --perturb none \
  --out "$OUT/smoke.jsonl" || { echo "[auto_eval] smoke failed"; exit 1; }
echo "[auto_eval] smoke ok"

# 4) full protocol: 50 trials per condition
for cond in none shift-light shift-medium shift-heavy; do
  echo "[auto_eval] condition=$cond start $(date)"
  python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 \
    --trials 50 --seed 0 --perturb "$cond" --out "$OUT/il_${cond}.jsonl"
  python /root/vla_rl/analyze_eval.py "$OUT/il_${cond}.jsonl"
done
python /root/vla_rl/analyze_eval.py "$OUT/il_*.jsonl"
for p in $(pgrep -f 'vla_probe/policy[_]server' || true); do kill "$p" || true; done

# 5) guarded RL pilot attempt (first smoke of the RLinf integration; 45 min cap)
echo "[auto_eval] RL pilot start $(date)"
timeout 2700 env MUJOCO_GL=egl WANDB_MODE=disabled python scripts/rl_train.py \
  model=pi05_nut_insert simulator=nut_insert \
  actor.model.model_path="$CKPT" \
  runner.max_steps=2 runner.save_interval=100 \
  actor.micro_batch_size=1 actor.global_batch_size=16 \
  runner.logger.experiment_name=nut_insert_pilot > "$OUT/rl_pilot.log" 2>&1
echo "[auto_eval] RL pilot exit=$? $(date)"
tail -40 "$OUT/rl_pilot.log"

echo "[auto_eval] done $(date)"
