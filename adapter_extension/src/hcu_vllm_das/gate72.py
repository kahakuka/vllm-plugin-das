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
    x = tl.load(X + idx).to(tl.float32)
    if G is not None:
        g = tl.load(G + row * STRIDE + cols).to(tl.float32)
        sigmoid = tl.div_rn(1., 1. + tl.exp(-g)).to(tl.bfloat16).to(tl.float32)
        x = (x * sigmoid).to(tl.bfloat16).to(tl.float32)
    y=x
    maximum = tl.maximum(tl.max(tl.abs(y)), 1e-10)
    q = libdevice.nearbyint(y * (127 / maximum)).to(tl.int8)
    tl.store(Q + idx, q)
    tl.store(S + row, maximum / 127)


def quant(x, g, warps):
    assert x.shape == (x.shape[0], 8192) and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert g is None or (g.shape == x.shape and g.dtype == x.dtype and g.stride(1) == 1)
    stride = g.stride(0) if g is not None else 10816
    q = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    if warps == 8 and x.shape[0] in (72, 78, 84, 90):
        _quant[(x.shape[0],)](x, g, q, s, stride, num_warps=8, num_stages=1,
                              schedule_hint="memory-bound-attention", misched_regpressure=False)
    else:
        _quant[(x.shape[0],)](x, g, q, s, stride, num_warps=warps, num_stages=1)
    return q, s
