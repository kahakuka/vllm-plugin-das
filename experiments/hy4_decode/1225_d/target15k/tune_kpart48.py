"""Compare exact INT32 partial products to the installed INT8 projection plans."""
from statistics import median
import torch
import triton
import triton.language as tl
from hcu_adapter.kernels import int8_scaled_mm_cpp as mm
from tune_gate48 import bench, check


@triton.jit
def _part(A, W, P, N: tl.constexpr, K: tl.constexpr, S: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    k = part * (K // S) + tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.int32)
    for j in range(0, K // S, BK):
        a = tl.load(A + m[:, None] * K + k[None, :] + j, mask=m[:, None] < 48, other=0)
        w = tl.load(W + n[:, None] * K + k[None, :] + j)
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
    tl.store(P + (part * 48 + m[:, None]) * N + n[None, :], acc, mask=m[:, None] < 48)


@triton.jit
def _finish(P, SA, SW, Y, N: tl.constexpr, S: tl.constexpr, ORDER: tl.constexpr):
    x = tl.program_id(0) * 256 + tl.arange(0, 256)
    s = tl.arange(0, S)
    acc = tl.sum(tl.load(P + s[:, None] * 48 * N + x[None, :]), 0).to(tl.float32)
    a = tl.load(SA + x // N)
    b = tl.load(SW + x % N)
    if ORDER == 0:
        out = (acc * b) * a
    elif ORDER == 1:
        out = (acc * a) * b
    else:
        out = acc * (a * b)
    tl.store(Y + x, out)


def trial(n, k):
    check()
    a = torch.randint(-127,128,(48,k),device='cuda',dtype=torch.int8)
    w = torch.randint(-127,128,(n,k),device='cuda',dtype=torch.int8)
    sa = torch.rand(48,1,device='cuda') * .01
    sw = torch.rand(n,1,device='cuda') * .01

    def base():
        return mm.try_scaled_mm(a,w,sa,sw)

    def project(params, order):
        s, bm, bn, bk, warps, stages = params
        p = torch.empty((s,48,n),device='cuda',dtype=torch.int32)
        y = torch.empty((48,n),device='cuda',dtype=torch.bfloat16)
        _part[(n//bn,triton.cdiv(48,bm),s)](a,w,p,n,k,s,bm,bn,bk,num_warps=warps,num_stages=stages)
        _finish[(48*n//256,)](p,sa,sw,y,n,s,order,num_warps=1)
        return y

    first = (4,64,64,128,4,2)
    choices = [0,1,2]
    for _ in range(6):
        sa.uniform_(0,.01)
        sw.uniform_(0,.01)
        a.random_(-127,128)
        y = base()
        choices = [i for i in choices if torch.equal(project(first,i), y)]
    print(n, 'orders', choices)
    if len(choices) != 1:
        return
    order, = choices
    for _ in range(3):
        us, (ref,) = bench(base)
    print(n,'baseline',us)
    best = (float('inf'),None)
    for bm,bn,bk,warps,stages in [(64,64,128,4,2),(64,64,128,2,1),(64,64,64,2,2),
                                 (32,64,128,2,2),(16,64,128,1,2),(16,64,256,2,1),
                                 (64,128,64,4,2),(32,128,128,4,1)]:
        if n % bn:
            continue
        for s in (1,2,4,8):
            check()
            params = s,bm,bn,bk,warps,stages
            cost, (out,) = bench(lambda: project(params,order))
            assert ref.equal(out), params
            print(n,params,cost)
            best = min(best,(cost,params))
    times = [[],[]]
    for i in range(8):
        check()
        a.random_(-127,128)
        if i==0:
            a[:2].fill_(127)
            w[:2].fill_(127)
            a[2].zero_()
        ref = base()
        for j in (i%2,1-i%2):
            us, (actual,) = bench((base,lambda: project(best[1],order))[j])
            assert actual.equal(ref)
            times[j].append(us)
    print(n,'best',best, 'paired',list(map(median,times)))


if __name__ == '__main__':
    torch.manual_seed(329)
    for shape in [(10816,6144),(6144,8192)]:
        trial(*shape)
