"""Project the NoPE channels and write the unchanged 64 RoPE channels in one launch."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(A, W, PE, Y, M: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    h = tl.program_id(2)
    block = tl.program_id(0)
    col = block * BN + tl.arange(0, BN)
    row = tl.program_id(1) * BM + tl.arange(0, BM)
    k = tl.arange(0, 64)
    acc = tl.full((BM, BN), 0., tl.float32)
    for i in range(0, 192, 64):
        x = tl.load(A + h * 256 + row[:, None] * 8192 + i + k[None, :],
                    mask=row[:, None] < M, other=0.)
        w = tl.load(W + h * 98304 + i + k[:, None] + col[None, :] * 192)
        acc = tl.dot(x, w, acc)
    offset = (h + row[:, None] * 32) * 576
    tl.store(Y + offset + col[None, :], acc, mask=row[:, None] < M)
    if block == 0:
        pe = tl.load(PE + h * 256 + row[:, None] * 8192 + k[None, :],
                     mask=row[:, None] < M, other=0.)
        tl.store(Y + offset + 512 + k[None, :], pe, mask=row[:, None] < M)


def pack(a, w, pe, bm, bn, warps):
    m = a.shape[1]
    if not (a.shape == (32, m, 192) and w.shape == (32, 192, 512)
            and pe.shape == (m, 32, 64) and a.is_cuda and a.device == w.device == pe.device
            and a.dtype == w.dtype == pe.dtype == torch.bfloat16
            and a.stride() == (256, 8192, 1) and w.stride() == (98304, 1, 192)
            and pe.stride() == (8192, 256, 1)):
        return None
    y = a.new_empty((m, 32, 576))
    _pack[(512 // bn, triton.cdiv(m, bm), 32)](
        a, w, pe, y, m, bm, bn, num_warps=warps, num_stages=1)
    return y
