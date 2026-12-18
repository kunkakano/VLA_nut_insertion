#!/usr/bin/env bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate fluxvla
cd /root/FluxVLA
export MUJOCO_GL=egl
OUT=/root/vla_eval/v2_priv/form
mkdir -p "$OUT"
ARGS="--host 127.0.0.1 --port 9999 --priv --control-freq 10 --max-steps 900 --force-steps 1 --execute-horizon 10 --trials 50 --seed 0"
echo "[formal] start $(date)" >> /root/vla_eval/v2_priv/formal_progress.log
for cond in none shift-light shift-medium shift-heavy; do
  echo "[formal] $cond start $(date)" >> /root/vla_eval/v2_priv/formal_progress.log
  python /root/vla_rl/eval_policy.py $ARGS --perturb "$cond" --out "$OUT/formal_${cond}.jsonl" > "$OUT/formal_${cond}.log" 2>&1
  python /root/vla_rl/analyze_eval.py "$OUT/formal_${cond}.jsonl" >> "$OUT/formal_summary.txt" 2>&1
  echo "[formal] $cond done $(date)" >> /root/vla_eval/v2_priv/formal_progress.log
done
echo "[formal] all done $(date)" >> /root/vla_eval/v2_priv/formal_progress.log
