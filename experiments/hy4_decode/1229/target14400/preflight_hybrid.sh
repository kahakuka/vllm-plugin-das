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
if [[ "$D_OVERLAY" == lead72 || "$D_OVERLAY" == mergecast72 || "$D_OVERLAY" == sum72 || "$D_OVERLAY" == slots72 || "$D_OVERLAY" == castslots72 || "$D_OVERLAY" == localq72 || "$D_OVERLAY" == act72 || "$D_OVERLAY" == double72 || "$D_OVERLAY" == coreq72 || "$D_OVERLAY" == blend72 || "$D_OVERLAY" == shard72 || "$D_OVERLAY" == twin72 ]]; then
    echo "bdfd2a806b3e80f3aa8eb421ed00d39f16a99ba24b062bb4ff6fad928b2eb6e2  $D_OVERLAY/vllm/model_executor/layers/attention/qpack72.py" | sha256sum --check --status
    grep -q '^verified 72 strided rotary, pack and index over 8 inputs' logs/check_qviews72.log
else
    cmp qpack72.py "$D_OVERLAY/vllm/model_executor/layers/attention/qpack72.py"
fi
cmp gate72.py "$D_OVERLAY/hcu_vllm_das/gate72.py"
if [[ "$D_MAP" == wave72.json ]]; then python3 check_wave72.py; fi
if [[ "$D_MAP" == rank72.json ]]; then python3 check_rank72.py; fi
