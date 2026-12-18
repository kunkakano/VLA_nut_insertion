#!/usr/bin/env bash
# 后台 watcher：每次训练保存 checkpoint 后，把对应的 LoRA adapter 快照一份（~291MB）。
BASE=/root/FluxVLA/work_dirs/il_baseline
LOG=$BASE/adapters/watch.log
mkdir -p "$BASE/adapters"
echo "$(date) watcher start" >> "$LOG"
while true; do
  link=$(readlink "$BASE/checkpoints/latest-checkpoint.pt" 2>/dev/null || true)
  step=$(echo "$link" | grep -o 'step-[0-9]*' | head -1)
  if [ -n "$step" ] && [ ! -f "$BASE/adapters/$step/adapter_model.safetensors" ]; then
    mkdir -p "$BASE/adapters/$step"
    cp "$BASE/adapter_model.safetensors" "$BASE/adapters/$step/adapter_model.safetensors" 2>/dev/null || true
    cp "$BASE/adapter_config.json" "$BASE/adapters/$step/adapter_config.json" 2>/dev/null || true
    echo "$(date) snapshotted $step" >> "$LOG"
  fi
  sleep 15
done
