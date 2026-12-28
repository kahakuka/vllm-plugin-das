#!/bin/bash
set -eu
test ! -e "$2"
cp -a "$1" "$2"
patch -p1 -d "$2" --no-backup-if-mismatch < ../ticks.patch
sed -i "s/cfg.parallel_config.data_parallel_rank != 0/torch.distributed.get_rank() != 0/;s/f'ticks_/f'${2}_/" "$2"/hcu_vllm_das/stamp.py
bash diff_tp.sh "$2"
