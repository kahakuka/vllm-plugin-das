#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for m in 24 27 30 33 36; do
    HIP_VISIBLE_DEVICES=$((m/3)) timeout -k 10 130 python3 -u tune_ihc_load.py "$m" >"logs/ihcload$m.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid" || echo "Exclude incomplete iHC test";done
python3 lease.py check
