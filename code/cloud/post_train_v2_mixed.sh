#!/usr/bin/env bash
# v2 混合训练（il_v2_mixed）结束后快评：none 20 + shift-light 10；>=2 成功则跑正式 4x50。
set -o pipefail
RUN=il_v2_mixed
OUT=/root/vla_eval/v2_mixed
SWEEP=$OUT/form
mkdir -p "$OUT" "$SWEEP"
exec >> "$OUT/post_train.log" 2>&1
echo "[postMIX] start $(date)"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate fluxvla
cd /root/FluxVLA
stop_servers () { for p in $(pgrep -f 'vla_probe/policy[_]server' || true); do kill "$p" 2>/dev/null || true; done; sleep 2; }
wait_ready () {
  local log=$1
  for i in $(seq 1 60); do
    if grep -q 'listening' "$log" 2>/dev/null; then return 0; fi
    if grep -q 'Traceback' "$log" 2>/dev/null; then return 1; fi
    sleep 10
  done
  return 1
}
for i in $(seq 1 960); do if ! pgrep -f 'scripts/train[.]py' >/dev/null; then break; fi; sleep 30; done
sleep 20
if pgrep -f 'scripts/train[.]py' >/dev/null; then echo "[postMIX] training still running, abort"; exit 1; fi
echo "[postMIX] training finished $(date)"
for i in $(seq 1 60); do
  link=$(readlink work_dirs/$RUN/checkpoints/latest-checkpoint.pt || true)
  case "$link" in *step-020000*) break;; esac
  sleep 10
done
AD=$(ls -d work_dirs/$RUN/adapters/step-* 2>/dev/null | sort | tail -1)
if [ -z "$AD" ] || [ ! -f "$AD/adapter_model.safetensors" ]; then echo "[postMIX] no adapter snapshot"; exit 1; fi
echo "[postMIX] adapter=$AD latest=$(readlink work_dirs/$RUN/checkpoints/latest-checkpoint.pt)"
export MUJOCO_GL=egl
CFG=configs/pi05/pi05_paligemma_nut_insert_v2_mixed_lora.py
stop_servers
setsid bash -c "exec python /root/vla_probe/policy_server.py --port 9999 --bf16 --config $CFG --adapter '$AD'" > "$OUT/policy_server.log" 2>&1 < /dev/null &
if ! wait_ready "$OUT/policy_server.log"; then
  echo "[postMIX] bf16 server failed -> fp32"; tail -5 "$OUT/policy_server.log"; stop_servers
  setsid bash -c "exec python /root/vla_probe/policy_server.py --port 9999 --config $CFG --adapter '$AD'" > "$OUT/policy_server.log" 2>&1 < /dev/null &
  wait_ready "$OUT/policy_server.log" || { echo "[postMIX] server failed"; exit 1; }
fi
grep -E '\[server\] (adapter|cast|loaded|listening)' "$OUT/policy_server.log"
V2ARGS="--control-freq 10 --max-steps 900 --force-steps 1 --execute-horizon 10"
python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 $V2ARGS --trials 20 --seed 0 --perturb none --out "$SWEEP/quick_none.jsonl"
python /root/vla_rl/analyze_eval.py "$SWEEP/quick_none.jsonl"
python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 $V2ARGS --trials 10 --seed 0 --perturb shift-light --out "$SWEEP/quick_light.jsonl"
python /root/vla_rl/analyze_eval.py "$SWEEP/quick_light.jsonl"
NS=$(python -c "import json;print(sum(bool(json.loads(l)['success']) for l in open('$SWEEP/quick_none.jsonl')))")
echo "[postMIX] quick none=$NS/20"
if [ "$NS" -ge 2 ]; then
  echo "[postMIX] formal 4x50 start $(date)"
  for cond in none shift-light shift-medium shift-heavy; do
    python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 $V2ARGS --trials 50 --seed 0 --perturb "$cond" --out "$SWEEP/formal_${cond}.jsonl"
    python /root/vla_rl/analyze_eval.py "$SWEEP/formal_${cond}.jsonl"
  done
  echo "[postMIX] formal done $(date)"
else
  echo "[postMIX] quick none=$NS/20 low -> skip formal"
fi
stop_servers
echo "[postMIX] all done $(date)"
