#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none
pids=()
for pair in '1 24' '2 27' '3 30' '5 36'; do
    read -r gpu rows <<<"$pair"
    HIP_VISIBLE_DEVICES="$gpu" timeout -k 10 150 python3 -u tune_ihc_group.py "$rows" >"logs/group$rows.log" 2>&1 &
    pids+=("$!")
done
for pair in '7 48' '8 72'; do
    read -r gpu rows <<<"$pair"
    HIP_VISIBLE_DEVICES="$gpu" timeout -k 10 150 python3 -u tune_order72.py "$rows" >"logs/order$rows.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || echo "Exclude iHC candidate"; done
python3 lease.py check
