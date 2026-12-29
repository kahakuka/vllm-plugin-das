#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
export PYTHONPATH="$PWD/forward54" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for m in 48 54 60 66 72; do
    HIP_VISIBLE_DEVICES=$((m/6-6)) timeout -k 10 160 python3 -u tune_kq.py "$m" >"logs/kq$m.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid" || echo 'Exclude incomplete KQ probe'; done
python3 lease.py check
