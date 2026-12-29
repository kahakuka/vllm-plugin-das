#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
declare -a pids=()
for pair in '1 qpack72' '2 reuse72' '3 gate72'; do
    read -r gpu name <<<"$pair"
    HIP_VISIBLE_DEVICES="$gpu" timeout -k 10 240 python3 -u "tune_$name.py" >"logs/tune_$name.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid" || echo "Offline candidate failed, excluded from service"
done
python3 lease.py check
