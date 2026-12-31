import torch
import triton
import triton.language as tl


@triton.jit
def _project(A, W, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    lanes = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0., tl.float32)
    for offset in range(0, K, BK):
        a = tl.load(A + rows[:, None] * K + offset + lanes[None, :],
                    mask=rows[:, None] < M, other=0.)
        w = tl.load(W + cols[:, None] * K + offset + lanes[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask=rows[:, None] < M)


def project(a, w, bm, bn, bk, warps, stages, **opts):
    m, k = a.shape
    n = w.shape[0]
    assert n % bn == k % bk == 0 and a.is_contiguous() and w.is_contiguous()
    y = torch.empty((m, n), device=a.device, dtype=torch.float32)
    _project[(n // bn, triton.cdiv(m, bm))](a, w, y, m, n, k, bm, bn, bk,
                                             num_warps=warps, num_stages=stages, **opts)
    return y



_seen = set()


def apply(a, w):
    m = a.shape[0]
    use = (m in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90) and a.shape[1] == 6144 and w.shape == (60416, 6144)
           and a.dtype == w.dtype == torch.bfloat16 and a.is_cuda
           and a.is_contiguous() and w.is_contiguous())
    if not use:
        return torch.mm(a, w.t(), out_dtype=torch.float32)
    if m in (66, 78, 84, 90):
        y = project(a,w,*[128, 128, 128, 4, 1],**{'misched_regpressure': False})
    elif m == 72:
        y = project(a, w, 128, 128, 128, 4, 1)
    else:
        y = project(a, w, 16 if m <= 16 else 64, 64, 128, 2, 1)
    if m not in _seen:
        if not torch.cuda.is_current_stream_capturing():
            ref = torch.mm(a, w.t(), out_dtype=torch.float32)
            if not torch.equal(y, ref):
                raise RuntimeError("HY4 projection mismatch")
            print("HY4 vocab128 verified" if m in (72, 78) else "HY4 lm44 verified", m, flush=True)
        else:
            print("HY4 lm44 captured", m, flush=True)
        _seen.add(m)
    return y
