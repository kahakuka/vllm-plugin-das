"""Check 44-row HY4 Q and V batch GEMMs on the service layouts."""
import time
import torch
import triton
import triton.language as tl
from lease import check
from tune_head import bench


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


if __name__ == '__main__':
    check()
    start = time.monotonic()
    torch.manual_seed(4412)
    def rand(*dims):
        return torch.randn(*dims, device='cuda', dtype=torch.bfloat16)
    for name, x, w in [('q', rand(44, 32, 256)[:, :, :192], rand(32, 512, 192).transpose(1, 2)),
                       ('v', rand(44, 32, 512), rand(32, 512, 256))]:
        a = x.transpose(0, 1)
        y = torch.empty((44, 32, w.shape[2]), device=x.device, dtype=x.dtype).transpose(0, 1)
        base, ref = bench(lambda: torch.bmm(a, w, out=y))
        print(name, 'torch.bmm', base, a.stride(), w.stride(), y.stride())
        for bm in (16, 32, 64):
            for bn, bk, warps, stages in [(32, 64, 1, 1), (64, 64, 2, 1),
                                          (64, 64, 2, 2), (128, 64, 4, 1),
                                          (64, 32, 2, 1), (128, 32, 4, 2)]:
                check()
                if time.monotonic() - start > 55:
                    raise SystemExit('time budget reached')
                params = (bm, bn, bk, warps, stages)
                try:
                    us, actual = bench(lambda: run(a, w, y, *params))
                    print(name, params, us, torch.equal(ref, actual),
                          (ref != actual).sum().item())
                except triton.runtime.errors.OutOfResources:
                    print('oversized', params)
        print(name, 'torch.bmm end', bench(lambda: torch.bmm(a, w, out=y))[0])

