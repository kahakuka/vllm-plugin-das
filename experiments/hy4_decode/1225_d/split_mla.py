"""Split the existing 2048 selected keys, then merge the BF16 partials in FP32."""
import torch
import triton
import triton.language as tl

@triton.jit
def _merge(V, M, L, S, O, OM, OL, PARTS: tl.constexpr, SINK: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    i = (row * PARTS + tl.arange(0, PARTS)) * 64 + head
    m = tl.load(M + i)
    x = tl.where(m == -float('inf'), -float('inf'), tl.load(L + i))
    peak = tl.max(x, 0)
    if SINK:
        sink = tl.load(S + head)
        peak = tl.maximum(peak, sink)
    peak = tl.where(peak == -float('inf'), 0., peak)
    w = tl.exp(x - peak)
    z = tl.sum(w, 0)
    j = row * 64 + head
    tl.store(OM + j, tl.max(m, 0))
    tl.store(OL + j, tl.where(z > 0, peak + tl.log(z), float('inf')))
    if SINK:
        z += tl.exp(sink - peak)
    cols = tl.arange(0, 512)
    v = tl.load(V + i[:, None] * 512 + cols[None, :]).to(tl.float32)
    y = tl.sum(tl.where(w[:, None] > 0, v * w[:, None], 0.), 0)
    tl.store(O + j * 512 + cols, tl.where(z > 0, y / z, 0.))

def split(q, kv, ids, scale, sink, length, out, parts):
    from flash_mla import flash_mla_sparse_fwd
    rows = q.shape[0]
    width = 2048 // parts
    if length is not None:
        idx = torch.arange(2048, device=q.device, dtype=torch.int32)
        ids = ids.masked_fill(idx >= length.view(-1, 1, 1), -1)
    v, m, l = flash_mla_sparse_fwd(q.repeat_interleave(parts, 0), kv,
                                  ids.reshape(rows * parts, 1, width), scale, 512)
    assert v.is_contiguous() and m.is_contiguous() and l.is_contiguous()
    if out is None:
        out = v.new_empty((rows,64,512))
    assert out.is_contiguous() and out.shape == (rows,64,512)
    om, ol = m.new_empty(rows,64), l.new_empty(rows,64)
    _merge[(rows,64)](v,m,l,sink,out,om,ol,parts,sink is not None,num_warps=2)
    return out, om, ol
