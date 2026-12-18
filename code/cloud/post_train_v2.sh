#!/usr/bin/env bash
# v2 (10Hz) 训练结束后的自动快评：none 20 + shift-light 10；成功>=2 则跑正式 4x50。
set -o pipefail
OUT=/root/vla_eval/v2
SWEEP=$OUT/form
mkdir -p "$OUT" "$SWEEP"
exec >> "$OUT/post_train.log" 2>&1
echo "[postV2] start $(date)"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate fluxvla
cd /root/FluxVLA

stop_servers () { for p in $(pgrep -f 'vla_probe/policy[_]server' || true); do kill "$p" 2>/dev/null || true; done; sleep 2; }
wait_ready () {
  local log=$1
  for i in $(seq 1 45); do
    if grep -q 'listening' "$log" 2>/dev/null; then return 0; fi
    if grep -q 'Traceback' "$log" 2>/dev/null; then return 1; fi
    sleep 10
  done
  return 1
}
start_server_ckpt () {
  stop_servers
  setsid bash -c "exec python /root/vla_probe/policy_server.py --port 9999 --bf16 --ckpt '$1'" > "$2" 2>&1 < /dev/null &
  wait_ready "$2" && return 0
  echo "[postV2] bf16 server failed -> fp32"; tail -10 "$2"; stop_servers
  setsid bash -c "exec python /root/vla_probe/policy_server.py --port 9999 --ckpt '$1'" > "$2" 2>&1 < /dev/null &
  wait_ready "$2"
}

for i in $(seq 1 720); do if ! pgrep -f 'scripts/train[.]py' >/dev/null; then break; fi; sleep 60; done
sleep 20
if pgrep -f 'scripts/train[.]py' >/dev/null; then echo "[postV2] training still running, abort"; exit 1; fi
echo "[postV2] training finished $(date)"
tail -c 3000 /root/train_il_v2.log | tr '\r' '\n' | grep 'Global Step' | tail -2
for i in $(seq 1 60); do
  link=$(readlink work_dirs/il_v2/checkpoints/latest-checkpoint.pt || true)
  case "$link" in *step-020000*) break;; esac
  sleep 10
done
CKPT=$(readlink -f work_dirs/il_v2/checkpoints/latest-checkpoint.pt || true)
if [ ! -f "$CKPT" ]; then echo "[postV2] no checkpoint"; exit 1; fi
echo "[postV2] final checkpoint=$CKPT"
export MUJOCO_GL=egl

if ! start_server_ckpt "$CKPT" "$OUT/policy_server.log"; then echo "[postV2] server failed"; exit 1; fi
grep -E '\[server\] (loaded|cast|listening)' "$OUT/policy_server.log"

V2ARGS="--control-freq 10 --max-steps 900 --force-steps 1 --execute-horizon 10"
python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 $V2ARGS --trials 20 --seed 0 --perturb none --out "$SWEEP/quick_none.jsonl"
python /root/vla_rl/analyze_eval.py "$SWEEP/quick_none.jsonl"
python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 $V2ARGS --trials 10 --seed 0 --perturb shift-light --out "$SWEEP/quick_light.jsonl"
python /root/vla_rl/analyze_eval.py "$SWEEP/quick_light.jsonl"

NS=$(python -c "import json;print(sum(bool(json.loads(l)['success']) for l in open('$SWEEP/quick_none.jsonl')))")
NL=$(python -c "import json;print(sum(bool(json.loads(l)['success']) for l in open('$SWEEP/quick_light.jsonl')))")
echo "[postV2] quick none=$NS/20 light=$NL/10"
if [ "$NS" -ge 2 ]; then
  echo "[postV2] formal 4x50 start $(date)"
  for cond in none shift-light shift-medium shift-heavy; do
    python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 $V2ARGS --trials 50 --seed 0 --perturb "$cond" --out "$SWEEP/formal_${cond}.jsonl"
    python /root/vla_rl/analyze_eval.py "$SWEEP/formal_${cond}.jsonl"
  done
  python /root/vla_rl/analyze_eval.py "$SWEEP/formal_*.jsonl" > "$OUT/results.txt" 2>&1
  echo "[postV2] formal done $(date)"; cat "$OUT/results.txt"
else
  echo "[postV2] quick none=$NS/20 too low -> skip formal"
fi
stop_servers
echo "[postV2] all done $(date)"
