#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
[[ -e logs/tp_mid.ok && -e logs/tp72.ok ]]
for m in 54 60 66; do grep -q "^verified mask $m" "logs/check_mask$m.log"; done
cmp qpack72.py "$D_OVERLAY/vllm/model_executor/layers/attention/qpack72.py"
cmp gate72.py "$D_OVERLAY/hcu_vllm_das/gate72.py"
if [[ "$D_MAP" == rank72.json ]]; then python3 check_rank72.py; fi
