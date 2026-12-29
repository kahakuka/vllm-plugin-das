"""Compare projections on alternating graph replays including scale and rounding probes."""
import sys
from statistics import median
import torch
import triton
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
from proj_split import run
from lease import check

def bench(g):
    for _ in range(4):
        g.replay()
    a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(40):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*25

def graph(fn):
    y=fn()
    assert y is not None
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y=fn()
    g.replay()
    return g,y

def tune(m,n,k):
    check()
    a=torch.randint(-127,128,(m,k),device='cuda',dtype=torch.int8)
    w=torch.randint(-127,128,(n,k),device='cuda',dtype=torch.int8)
    s=torch.rand(m,1,device='cuda')/100
    t=torch.rand(n,1,device='cuda')/100
    base,ref=graph(lambda:try_scaled_mm(a,w,s,t))
    print('shape',m,n,k,'native',bench(base),flush=True)
    candidates=[]
    for size in (64,72,80,96,128):
        if size<=m:continue
        x=a.new_zeros((size,k))
        z=s.new_zeros((size,1))
        def padded():
            x[:m].copy_(a)
            z[:m].copy_(s)
            return try_scaled_mm(x,w,z,t)[:m]
        g,y=graph(padded)
        ratios=[]
        for _ in range(5):
            a.random_(-127,128)
            s.uniform_(0,.01)
            base.replay()
            g.replay()
            if not y.equal(ref): break
            ratios.append(bench(g)/bench(base))
        else:
            print('padded',m,n,k,size,round(median(ratios),4),round(max(ratios),4),flush=True)
    for bm,bn,warps in [(64,64,4),(64,64,2),(64,128,4),(32,128,4)]:
        for bk,stages,instr,split in [(64,2,16,2),(128,2,16,2),(64,1,16,2),(64,2,32,2),(64,2,16,4),(128,2,16,4)]:
            check()
            p=(bm,bn,bk,warps,stages,instr,split)
            try:
                g,y=graph(lambda:run(a,w,s,t,*p))
            except triton.runtime.errors.OutOfResources:
                continue
            if not y.equal(ref):continue
            times=[bench(g) for _ in range(3)]
            candidates.append((median(times),p))
    for _,p in sorted(candidates)[:3]:
        g,y=graph(lambda:run(a,w,s,t,*p))
        ratios=[]
        for j in range(12):
            a.random_(-127,128)
            w.random_(-127,128)
            s.uniform_(0,.02)
            t.uniform_(0,.02)
            if j==2:s.zero_()
            if j==4:a.fill_(-127)
            if j==5:s.fill_(1.)
            base.replay()
            g.replay()
            if not y.equal(ref):break
            u,v=(bench(g),bench(base)) if j%2 else tuple(reversed([bench(base),bench(g)]))
            ratios.append(u/v)
        else:
            print('verified',m,n,k,p,round(median(ratios),4),round(max(ratios),4),flush=True)

torch.manual_seed(2913)
n,k=map(int,sys.argv[1:3])
for m in (60,66,54):
    tune(m,n,k)
print("complete",n,k)
