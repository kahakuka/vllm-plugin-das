"""Project the NoPE channels and write the unchanged 64 RoPE channels in one launch."""
import torch
import triton
import triton.language as tl


@triton.jit
def _tile(row, h, col):
    # Each group of 16 heads maps to a wave. A lane owns four adjacent
    # channels and the corresponding four channels 16 columns later.
    return (row[:, None] * 36864 + col[None, :] // 64 * 4096
            + col[None, :] // 32 % 2 * 2048 + h // 16 * 512
            + col[None, :] // 4 % 4 * 128 + h % 16 * 8
            + col[None, :] // 16 % 2 * 4 + col[None, :] % 4)


@triton.jit
def _pack(A, W, PE, Y, M: tl.constexpr, STRIDE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, HEADS: tl.constexpr = 32):
    h = tl.program_id(2)
    block = tl.program_id(0)
    col = block * BN + tl.arange(0, BN)
    row = tl.program_id(1) * BM + tl.arange(0, BM)
    k = tl.arange(0, 64)
    acc = tl.full((BM, BN), 0., tl.float32)
    for i in range(0, 192, 64):
        x = tl.load(A + h * 256 + row[:, None] * STRIDE + i + k[None, :],
                    mask=row[:, None] < M, other=0.)
        w = tl.load(W + h * 98304 + i + k[:, None] + col[None, :] * 192)
        acc = tl.dot(x, w, acc)
    offset = (h + row[:, None] * HEADS) * 576
    if HEADS == 64:
        tl.store(Y + _tile(row, h, col), acc, mask=row[:, None] < M)
    else:
        tl.store(Y + offset + col[None, :], acc, mask=row[:, None] < M)
    if block == 0:
        pe = tl.load(PE + h * 256 + row[:, None] * STRIDE + k[None, :],
                     mask=row[:, None] < M, other=0.)
        if HEADS == 64:
            tl.store(Y + _tile(row, h, 512 + k), pe, mask=row[:, None] < M)
        else:
            tl.store(Y + offset + 512 + k[None, :], pe, mask=row[:, None] < M)


def pack(a, w, pe, bm, bn, warps):
    m = a.shape[1]
    if not (a.shape == (32, m, 192) and w.shape == (32, 192, 512)
            and pe.shape == (m, 32, 64) and a.is_cuda and a.device == w.device == pe.device
            and a.dtype == w.dtype == pe.dtype == torch.bfloat16
            and a.stride() in ((256, 8192, 1), (256, 12288, 1)) and w.stride() == (98304, 1, 192)
            and pe.stride() == (a.stride(1), 256, 1)):
        return None
    y = a.new_empty((m, 32, 576))
    if m in (66, 72, 78, 84, 90):
        bm,bn,warps,stages,opts = 128,128,4,2,{'schedule_hint': 'memory-bound-attention'}
    else:
        stages,opts=1,{}
    _pack[(512 // bn, triton.cdiv(m, bm), 32)](
        a, w, pe, y, m, a.stride(1), bm, bn, num_warps=warps, num_stages=stages,**opts)
    return y
