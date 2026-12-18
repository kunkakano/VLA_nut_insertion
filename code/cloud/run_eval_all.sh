#!/usr/bin/env bash
# 云端评测编排：起 policy server → 跑 4 个条件 → 汇总。
# 用法: bash run_eval_all.sh <ckpt.pt> <trials> <out_dir> [extra eval args]
set -euo pipefail
CKPT=${1:?ckpt}; TRIALS=${2:-50}; OUT=${3:?out_dir}
EXTRA=${4:-}
source /root/miniconda3/etc/profile.d/conda.sh
conda activate fluxvla
cd /root/FluxVLA
mkdir -p "$OUT"
# stop old server
for p in $(pgrep -f 'vla_probe/policy[_]server' || true); do kill "$p" || true; done
sleep 2
setsid nohup python /root/vla_probe/policy_server.py --port 9999 --bf16 \
  --ckpt "$CKPT" > /root/policy_server_eval.log 2>&1 < /dev/null &
for i in $(seq 1 40); do
  if grep -q 'listening' /root/policy_server_eval.log; then break; fi
  if grep -q 'Traceback' /root/policy_server_eval.log; then
    echo 'server failed'; tail -30 /root/policy_server_eval.log; exit 1; fi
  sleep 10
done
export MUJOCO_GL=egl
for cond in none shift-light shift-medium shift-heavy; do
  echo "=== condition $cond ($(date +%H:%M:%S)) ==="
  python /root/vla_rl/eval_policy.py --host 127.0.0.1 --port 9999 \
    --trials "$TRIALS" --seed 0 --perturb "$cond" \
    --out "$OUT/il_${cond}.jsonl" $EXTRA | tee -a "$OUT/summary.log"
done
echo "=== all done $(date +%H:%M:%S) ==="
for p in $(pgrep -f 'vla_probe/policy[_]server' || true); do kill "$p" || true; done
