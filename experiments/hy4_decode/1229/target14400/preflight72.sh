#!/usr/bin/env bash
set -euo pipefail
python3 lease.py check
export VLLM_PLUGINS=none HCU_ADAPTER_HOST=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ! -f logs/tp72.ok ]]; then
    tp_work=$(mktemp -d "$PWD/logs/tp72.XXXXXXXX")
    TP_WORK="$tp_work" timeout -k 15 210 python3 -m torch.distributed.run --standalone --nproc-per-node=16 probe_tp72.py >logs/probe_tp72.log 2>&1
    rmdir "$tp_work" 2>/dev/null || true
    [[ $(grep -c '^exact ' logs/probe_tp72.log) == 24 ]]
    touch logs/tp72.ok
fi
python3 lease.py check
if [[ ! -f hipc72.json && -f logs/profile72/loads44_15_00768.npy ]]; then
    HIP_VISIBLE_DEVICES=2 python3 -u tune_hipc72.py >logs/tune_hipc72.log 2>&1 &
    tuner=$!
fi
HIP_VISIBLE_DEVICES=3 python3 -u check_mask72.py >logs/check_mask72.log 2>&1
grep -q '^verified mask72' logs/check_mask72.log
[[ $(grep -c '^6 .* 0 0.0 None' logs/edges_ref.log) == 2 ]]
if [[ -n ${tuner:-} ]]; then wait "$tuner" || echo "See logs/tune_hipc72.log"; fi
python3 lease.py check
