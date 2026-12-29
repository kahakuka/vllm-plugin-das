#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none
pids=()
HIP_VISIBLE_DEVICES=4 timeout -k 10 140 python3 -u tune_ihc_group.py 33 >logs/group33.log 2>&1 &
pids+=("$!")
for m in 60 66; do
    HIP_VISIBLE_DEVICES=$((m/6-3)) timeout -k 10 180 python3 -u tune_high.py "$m" >"logs/tune$m.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid" || echo 'Exclude incomplete tuning'; done
python3 lease.py check
