import torch
import triton
import triton.language as tl
@triton.jit
def _bmm(A, W, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
         AM: tl.constexpr, AH: tl.constexpr, WK: tl.constexpr, WN: tl.constexpr,
         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    head = tl.program_id(2)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    inner = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0., tl.float32)
    for i in range(0, K, BK):
        a = tl.load(A + head * AH + rows[:, None] * AM + i + inner[None, :],
                    mask=rows[:, None] < M, other=0.)
        w = tl.load(W + head * K * N + (i + inner[:, None]) * WK + cols[None, :] * WN)
        acc = tl.dot(a, w, acc)
    tl.store(Y + (head + rows[:, None] * 32) * N + cols[None, :], acc,
             mask=rows[:, None] < M)


def run(a, w, y, bm, bn, bk, warps, stages):
    _, m, k = a.shape
    n = w.shape[2]
    _bmm[(n // bn, triton.cdiv(m, bm), 32)](
        a, w, y, m, n, k, a.stride(1), a.stride(0), w.stride(1), w.stride(2),
        bm, bn, bk, num_warps=warps, num_stages=stages)
    return y



_checked = False


def query(a, w, out):
    global _checked
    if not (a.shape[1] in (36, 42, 48, 54, 60, 66, 72, 78, 84) and a.shape == (32, a.shape[1], 192) and w.shape == (32, 192, 512)
            and out.shape == (32, a.shape[1], 512) and a.is_cuda
            and a.dtype == w.dtype == out.dtype == torch.bfloat16
            and a.stride() == (256, 8192, 1) and w.stride() == (98304, 1, 192)
            and out.stride() == (512, 16384, 1)):
        return torch.bmm(a, w, out=out)
    run(a, w, out, 64, 128, 64, 4, 1)
    if not _checked:
        if not torch.cuda.is_current_stream_capturing():
            ref = torch.empty_like(out)
            torch.bmm(a, w, out=ref)
            if not torch.equal(ref, out):
                raise RuntimeError('HY4 query BMM mismatch')
            print('HY4 Q44 verified', flush=True)
        else:
            print('HY4 Q44 captured', flush=True)
        _checked = True
    return out
