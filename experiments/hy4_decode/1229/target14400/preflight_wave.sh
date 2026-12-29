#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for m in 48 54 60 66; do
    HIP_VISIBLE_DEVICES=$((m/6)) timeout -k 10 180 python3 -u tune_wave.py "$m" >"logs/wave$m.log" 2>&1 &
    pids+=("$!")
done
for m in 48 54 60; do
    PYTHONPATH="$PWD/joint60" HIP_VISIBLE_DEVICES=$((m/6-8)) timeout -k 10 175 python3 -u check_joined_q.py "$m" >"logs/check_joined$m.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid" || echo "Exclude incomplete wave test";done
python3 lease.py check
