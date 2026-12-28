"""Split the existing 2048 selected keys, then merge the BF16 partials in FP32."""
import torch
import triton
import triton.language as tl

@triton.jit
def _merge2(V, M, L, S, O, OM, OL, PARTS: tl.constexpr, SINK: tl.constexpr, BLOCK: tl.constexpr, HEAD_FIRST: tl.constexpr):
    if HEAD_FIRST:
        row = tl.program_id(1)
        head = tl.program_id(0)
    else:
        row = tl.program_id(0)
        head = tl.program_id(1)
    i = (row * PARTS + tl.arange(0, PARTS)) * 32 + head
    m = tl.load(M + i)
    x = tl.where(m == -float('inf'), -float('inf'), tl.load(L + i))
    peak = tl.max(x, 0)
    if SINK:
        sink = tl.load(S + head)
        peak = tl.maximum(peak, sink)
    peak = tl.where(peak == -float('inf'), 0., peak)
    w = tl.exp(x - peak)
    z = tl.sum(w, 0)
    j = row * 32 + head
    if tl.program_id(2) == 0:
        tl.store(OM + j, tl.max(m, 0))
        tl.store(OL + j, tl.where(z > 0, peak + tl.log(z), float('inf')))
    if SINK:
        z += tl.exp(sink - peak)
    cols = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(V + i[:, None] * 512 + cols[None, :]).to(tl.float32)
    y = tl.sum(tl.where(w[:, None] > 0, v * w[:, None], 0.), 0)
    tl.store(O + j * 512 + cols, tl.where(z > 0, y / z, 0.))

