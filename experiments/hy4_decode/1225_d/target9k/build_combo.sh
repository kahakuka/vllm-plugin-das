#!/bin/bash
set -eu
test ! -e "$2"
cp -a "$1" "$2"
patch -s -p1 -d "$2" < ../join2.patch
sed -i 's/16384/8192/g;s/    return qkv.contiguous(),gate/    return qkv,gate/' "$2/hcu_vllm_das/join_proj.py"
sed -i "s/^tuned_chain = bind_constructor(kernels.triton_ihc_post_pre_rms_norm, _LAUNCH)$/tuned_chain = bind_constructor(kernels.triton_ihc_post_pre_rms_norm, dict(_LAUNCH, _BLOCK_D=2048))/" "$2/hcu_vllm_das/hy4_ihc_launch.py"
bash diff_tp.sh "$2"
patch --dry-run -s -p1 -d row16 < "$2.patch"
