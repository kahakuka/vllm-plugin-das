#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none
HIP_VISIBLE_DEVICES=6 timeout -k 10 180 python3 -u tune54.py >logs/tune54.log 2>&1 &
pid=$!
bash probe_ihc.sh &
ihc_pid=$!
HIP_VISIBLE_DEVICES=4 timeout -k 10 120 python3 -u check_value.py >logs/check_value.log 2>&1 || echo "Exclude vproj72"
wait "$ihc_pid" || echo "Skip iHC"
wait "$pid" || echo "Exclude HIPC54"
python3 lease.py check
