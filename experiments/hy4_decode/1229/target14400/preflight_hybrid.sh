#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
if [[ "$D_OVERLAY" == hybrid72 && ! -e logs/check_tiled72.log ]]; then
    HIP_VISIBLE_DEVICES=6 timeout -k 10 180 python3 -u tune_value72.py >logs/tune_value72.log 2>&1 &
    value_pid=$!
    merge_pids=()
    for pair in '3 48' '4 72'; do
        read -r gpu rows <<<"$pair"
        PYTHONPATH="$PWD/tiled72" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES="$gpu" timeout -k 10 145 python3 -u tune_merge72.py "$rows" >"logs/tune_merge$rows.log" 2>&1 &
        merge_pids+=("$!")
    done
    for pid in "${merge_pids[@]}"; do wait "$pid" || echo "Exclude merge"; done
    PYTHONPATH="$PWD/tiled72" VLLM_PLUGINS=none HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=5 timeout -k 10 125 python3 -u check_mask72.py >logs/check_tiled72.log 2>&1 || echo "Exclude tiled72"
    wait "$value_pid" || echo "Exclude value72"
fi
[[ -e logs/tp_mid.ok && -e logs/tp72.ok ]]
for m in 54 60 66; do grep -q "^verified mask $m" "logs/check_mask$m.log"; done
cmp qpack72.py "$D_OVERLAY/vllm/model_executor/layers/attention/qpack72.py"
cmp gate72.py "$D_OVERLAY/hcu_vllm_das/gate72.py"
if [[ "$D_MAP" == rank72.json ]]; then python3 check_rank72.py; fi
