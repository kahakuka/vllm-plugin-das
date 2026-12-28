"""Compare BF16 vocab projection with FP32 accumulation at TP2, before serving."""
from statistics import median
import time
import torch
import triton
import triton.language as tl
from lease import check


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


def project(a, w, bm, bn, bk, warps, stages):
    m, k = a.shape
    n = w.shape[0]
    assert n % bn == k % bk == 0 and a.is_contiguous() and w.is_contiguous()
    y = torch.empty((m, n), device=a.device, dtype=torch.float32)
    _project[(n // bn, triton.cdiv(m, bm))](a, w, y, m, n, k, bm, bn, bk,
                                             num_warps=warps, num_stages=stages)
    return y


def bench(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = fn()
    for _ in range(4):
        graph.replay()
    samples = []
    u, v = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(5):
        u.record()
        for _ in range(12):
            graph.replay()
        v.record()
        v.synchronize()
        samples.append(u.elapsed_time(v) * 1000 / 12)
    return round(median(samples), 2), y.clone()


if __name__ == '__main__':
    check()
    torch.manual_seed(1229)
    start = time.monotonic()
    w = torch.randn(60416, 6144, dtype=torch.bfloat16, device='cuda')
    for m in (11, 44):
        a = torch.randn(m, 6144, dtype=w.dtype, device=w.device)
        us, ref = bench(lambda: torch.mm(a, w.t(), out_dtype=torch.float32))
        print(m, 'torch.mm', us, 'us')
        for bm in ([16, 32] if m == 11 else [64, 32]):
            for bn, bk, warps, stages in [(64, 64, 2, 2), (128, 64, 4, 2), (128, 128, 4, 2),
                                        (256, 64, 4, 2), (64, 128, 2, 1), (128, 64, 2, 1)]:
                check()
                if time.monotonic() - start > 65:
                    raise SystemExit('time budget reached')
                try:
                    params = (bm, bn, bk, warps, stages)
                    us, y = bench(lambda: project(a, w, *params))
                    print(m, params, us, 'us', 'identical', torch.equal(ref, y),
                          'max_abs', (ref - y).abs().max().item())
                except triton.runtime.errors.OutOfResources:
                    print('insufficient registers or shared memory', params)
