"""Fixed-shape HY4 elementwise gate with the two original BF16 rounding points."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _quant(X, G, Q, S, STRIDE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, 8192)
    idx = row * 8192 + cols
    g = tl.load(G + row * STRIDE + cols).to(tl.float32)
    x = tl.load(X + idx).to(tl.float32)
    sigmoid = tl.div_rn(1., 1. + tl.exp(-g)).to(tl.bfloat16).to(tl.float32)
    y = (x * sigmoid).to(tl.bfloat16).to(tl.float32)
    maximum = tl.maximum(tl.max(tl.abs(y)), 1e-10)
    q = libdevice.nearbyint(y * (127 / maximum)).to(tl.int8)
    tl.store(Q + idx, q)
    tl.store(S + row, maximum / 127)


def quant(x, g, warps):
    assert x.shape == g.shape == (x.shape[0], 8192) and x.dtype == g.dtype == torch.bfloat16
    assert x.is_contiguous() and g.stride(1) == 1
    q = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    if warps == 8 and x.shape[0] in (72, 78, 84, 90):
        _quant[(x.shape[0],)](x, g, q, s, g.stride(0), num_warps=8, num_stages=1,
                              schedule_hint="memory-bound-attention", misched_regpressure=False)
    else:
        _quant[(x.shape[0],)](x, g, q, s, g.stride(0), num_warps=warps, num_stages=1)
    return q, s
