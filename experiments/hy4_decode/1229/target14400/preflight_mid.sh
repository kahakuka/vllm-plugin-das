#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ! -f logs/tp_mid.ok ]]; then
    tp_work=$(mktemp -d "$PWD/logs/tp_mid.XXXXXXXX")
    TP_WORK="$tp_work" timeout -k 15 210 python3 -m torch.distributed.run --standalone --nproc-per-node=16 probe_tp_mid.py >logs/probe_tp_mid.log 2>&1
    rmdir "$tp_work" 2>/dev/null || true
    [[ $(grep -c '^exact ' logs/probe_tp_mid.log) == 72 ]]
    touch logs/tp_mid.ok
fi
python3 lease.py check

for m in 54 60 66; do
    HIP_VISIBLE_DEVICES=3 python3 -u check_mask_mid.py "$m" >"logs/check_mask$m.log" 2>&1
    grep -q "^verified mask $m" "logs/check_mask$m.log"
done
python3 lease.py check
