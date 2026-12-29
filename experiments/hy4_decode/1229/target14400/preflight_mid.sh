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

HIP_VISIBLE_DEVICES=2 timeout -k 5 200 python3 -u tune_reuse72.py >logs/tune_reuse72.log 2>&1 &
reuse_pid=$!
HIP_VISIBLE_DEVICES=5 timeout -k 5 80 python3 -u probe_stride72.py >logs/probe_stride72.log 2>&1 &
stride_pid=$!
HIP_VISIBLE_DEVICES=10 timeout -k 5 170 python3 -u tune_lt72.py >logs/tune_lt72.log 2>&1 &
lt_pid=$!
HIP_VISIBLE_DEVICES=7 timeout -k 5 150 python3 -u tune_hipc72.py 48 >logs/tune_hipc48in72.log 2>&1 &
hipc_pid=$!
for m in 54 60 66; do
    HIP_VISIBLE_DEVICES=3 python3 -u check_mask_mid.py "$m" >"logs/check_mask$m.log" 2>&1
    grep -q "^verified mask $m" "logs/check_mask$m.log"
done
wait "$lt_pid" || echo "LT trial excluded"
wait "$stride_pid" || echo "Stride trial excluded"
wait "$hipc_pid" || echo "HIPC16 trial excluded"
wait "$reuse_pid" || echo "D576 trial excluded"
python3 lease.py check
