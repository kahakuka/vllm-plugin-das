"""Specialize the K5 iHC pair for 24 local rows, keeping the reduction order."""
from pathlib import Path

source = Path('fast48/vllm/models/hy_v4/amd/triton_ihc.py').read_text()
first = source.index('@triton.jit\ndef _ihc_post_pre_rms_norm_stage1')
last = source.index('def triton_ihc_post(')
s = source[first:last].rstrip()
s = s.replace('    PARTIAL_STRIDE: tl.constexpr,\n):', '''    PARTIAL_STRIDE: tl.constexpr,
    TOKEN_FIRST: tl.constexpr,
):''', 1)
s = s.replace('    token_idx = tl.program_id(0).to(tl.int64)\n    split_idx = tl.program_id(1)', '''    token_idx = tl.program_id(0 if TOKEN_FIRST else 1)
    split_idx = tl.program_id(1 if TOKEN_FIRST else 0)''', 1)
s = s[:s.index('    offsets = split_idx')] + '''    tl.static_assert(HIDDEN_SIZE == 6144 and BLOCK_K == 1024 and HC_MULT == 4)
    cols = tl.arange(0, BLOCK_K)
    offsets = split_idx * BLOCK_K + cols
    channel = split_idx // 6
    hidden = (split_idx % 6) * BLOCK_K + cols
    gates = tl.load(attn_post_ptr + token_idx * HC_MULT + channel).to(tl.float32)
    x = tl.load(x_ptr + token_idx * HIDDEN_SIZE + hidden).to(tl.float32)
    residual = tl.load(residual_ptr + token_idx * K_TOTAL + offsets).to(tl.float32)
''' + s[s.index('    y = gates'):]
s = s.replace(' + offsets, y, mask=k_mask)', ' + offsets, y)').replace('    weight_mask = hc_mask[:, None] & k_mask[None, :]\n', '')
s = s.replace(', mask=weight_mask, other=0.0', '').replace('            mask=weight_mask,\n            other=0.0,\n','')
s = s.replace('    output_sum_squares =', '    saved = ()\n    output_sum_squares =').replace('        output_sum_squares +=','        saved += (output,)\n        output_sum_squares +=')
s = s[:s.rindex('        output = tl.zeros')] + '        output = saved[hidden_block_idx]\n' + s[s.index('        norm_weight = tl.load'):]
s = s.replace('    norm_eps: float,','    norm_eps: float,\n    token_first=True,\n    warps=4,\n    stride=9,')
s = s.replace('    partial_stride = 1 + 2 * hc_pow2','    partial_stride = stride')
s = s.replace('[(num_tokens, num_splits)]','[(num_tokens, num_splits) if token_first else (num_splits, num_tokens)]')
s = s.replace('        num_warps=_PRE_STAGE1_WARPS,','        TOKEN_FIRST=token_first,\n        num_warps=4,').replace('num_warps=_PRE_STAGE2_WARPS','num_warps=warps')
out = source[:source.index('from vllm import envs')]+'''import triton
import triton.language as tl

_BLOCK_K = 1024
_BLOCK_D = 2048


''' + s
Path('ihc48.py').write_text(out + '\n')
