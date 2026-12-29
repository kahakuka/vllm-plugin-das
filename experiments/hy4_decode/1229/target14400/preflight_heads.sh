#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none
pids=()
HIP_VISIBLE_DEVICES=9 timeout -k 10 95 python3 -u check_pair.py >logs/check_pair.log 2>&1 &
pids+=("$!")
for rows in 48 54 72; do
  HIP_VISIBLE_DEVICES=$((rows/6-6)) timeout -k 10 140 python3 -u tune_heads.py "$rows" >"logs/heads$rows.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude incomplete probe $pid"; done
python3 lease.py check
