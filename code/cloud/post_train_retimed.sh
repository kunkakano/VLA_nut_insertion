#!/usr/bin/env bash
# 重定时数据训练结束后的自动评测：
#   快评 none×20(标准 eh=10) / none×15(hold-extend) / shift-light×10(标准)
#   → 若 max(标准成功数, HE成功数) >= 2，按更优协议跑正式 4×50
set -o pipefail
OUT=/root/vla_eval/retimed
SWEEP=$OUT/form
mkdir -p "$OUT" "$SWEEP"
exec >> "$OUT/post_train.log" 2>&1
echo "[postR] start $(date)"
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
  echo "[postR] bf16 server failed -> fp32"; tail -10 "$2"; stop_servers
  setsid bash -c "exec python /root/vla_probe/policy_server.py --port 9999 --ckpt '$1'" > "$2" 2>&1 < /dev/null &
  wait_ready "$2"
}

# wait training
for i in $(seq 1 720); do if ! pgrep -f 'scripts/train[.]py' >/dev/null; then break; fi; sleep 60; done
sleep 20
if pgrep -f 'scripts/train[.]py' >/dev/null; then echo "[postR] training still running, abort"; exit 1; fi
echo "[postR] training finished $(date)"
tail -c 3000 /root/train_il_retimed.log | tr '\r' '\n' | grep 'Global Step' | tail -2
for i in $(seq 1 60); do
  link=$(readlink work_dirs/il_retimed/checkpoints/latest-checkpoint.pt || true)
  case "$link" in *step-020000*) break;; esac
  sleep 10
done
CKPT=$(readlink -f work_dirs/il_retimed/checkpoints/latest-checkpoint.pt || true)
if [ ! -f "$CKPT" ]; then echo "[postR] no checkpoint"; exit 1; fi
echo "[postR] final checkpoint=$CKPT"
export MUJOCO_GL=egl

if ! start_server_ckpt "$CKPT" "$OUT/policy_server.log"; then echo "[postR] server failed"; exit 1; fi
grep -E '\[server\] (loaded|cast|listening)' "$OUT/policy_server.log"

python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 --trials 20 --seed 0 --perturb none --out "$SWEEP/quick_none_std.jsonl"
python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 --trials 15 --seed 0 --perturb none --hold-extend --out "$SWEEP/quick_none_he.jsonl"
python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 --trials 10 --seed 0 --perturb shift-light --out "$SWEEP/quick_light_std.jsonl"
python /root/vla_rl/analyze_eval.py "$SWEEP/quick_*.jsonl"

NS=$(python -c "import json;print(sum(bool(json.loads(l)['success']) for l in open('$SWEEP/quick_none_std.jsonl')))")
NH=$(python -c "import json;print(sum(bool(json.loads(l)['success']) for l in open('$SWEEP/quick_none_he.jsonl')))")
echo "[postR] quick none: std=$NS/20 he=$NH/15"
BEST=0; PROTO=""
RS=$(python -c "print($NS/20.0)"); RH=$(python -c "print($NH/15.0)")
if [ "$NH" -ge 2 ] || [ "$NS" -ge 2 ]; then
  if python -c "import sys; sys.exit(0 if $RH > $RS + 0.10 else 1)"; then PROTO="--hold-extend"; fi
  echo "[postR] running formal 4x50, proto='$PROTO' $(date)"
  echo "proto=$PROTO" > "$OUT/protocol.txt"
  for cond in none shift-light shift-medium shift-heavy; do
    python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 --trials 50 --seed 0 --perturb "$cond" $PROTO --out "$SWEEP/formal_${cond}.jsonl"
    python /root/vla_rl/analyze_eval.py "$SWEEP/formal_${cond}.jsonl"
  done
  python /root/vla_rl/analyze_eval.py "$SWEEP/formal_*.jsonl" > "$OUT/results.txt" 2>&1
  echo "[postR] formal done $(date)"; cat "$OUT/results.txt"
else
  echo "[postR] quick success too low (std=$NS/20 he=$NH/15) -> skip formal 4x50"
fi
stop_servers
echo "[postR] all done $(date)"
