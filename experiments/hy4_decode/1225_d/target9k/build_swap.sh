#!/bin/bash
set -eu
test ! -e "$2"
cp -a "$1" "$2"
sed -i 's/PARALLEL: tl.constexpr = 32/PARALLEL: tl.constexpr = 48/;s/expert = tl.program_id(0)/expert = tl.program_id(1)/;s/row = tl.program_id(1)/row = tl.program_id(0)/;s/\[(experts, 32)\]/[(48, experts)]/' "$2/hcu_vllm_das/moe/hy4_native_activation.py"
sed -i 's/W_UV.transpose(0, 1))/W_UV.transpose(0, 1).contiguous())/;s/"W_UK_T", W_UK.permute(1, 2, 0))/"W_UK_T", W_UK.permute(1, 0, 2).contiguous().transpose(1, 2))/' "$2/vllm/model_executor/layers/attention/mla_attention.py"
sed -i "s|lib.plan_root=directory/'plans'|lib.plan_root=Path(__file__).resolve().parents[3]/'ltplans'|" "$2/hcu_adapter/kernels/int8_scaled_mm_cpp.py"
bash diff_tp.sh "$2"
patch --dry-run -s -p1 -d row16 < "$2.patch"
