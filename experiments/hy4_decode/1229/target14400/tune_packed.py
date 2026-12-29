from lease import check
check()
from statistics import median
import sys
import torch
import triton
from packed_proj import pack,run
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm


def graph(fn):
    g=torch.cuda.CUDAGraph()
    results=[fn(w) for w in bank]
    with torch.cuda.graph(g):
        results=[fn(w) for w in bank]
    g.replay()
    return g,results


def bench(g):
    g.replay()
    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(4):
        g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*1000/(4*len(weights))


torch.manual_seed(2159)
m,n,k=map(int,sys.argv[1:])
a=torch.randint(-127,128,(m,k),device='cuda',dtype=torch.int8)
weights=torch.randint(-127,128,(8,n,k),device='cuda',dtype=a.dtype)
s=torch.rand(m,1,device='cuda')/100
t=torch.rand(n,1,device='cuda')/100
bank=weights.unbind()
base,ref=graph(lambda w: try_scaled_mm(a,w,s,t))
print('vendor',m,n,k,median(bench(base) for _ in range(7)))
best=[]
for bk in (64,128):
    for packed in (True,False):
        bank=[pack(w,bk) for w in weights] if packed else weights.unbind()
        shapes=[(128,32,4),(128,64,4),(128,64,8),(128,128,8)] if m>64 else [(64,32,2),(64,64,4),(64,128,4)]
        for bm,bn,warps in shapes:
            check()
            for instr,stages in ((16,2),(32,2),(16,1)):
                p=(bm,bn,bk,warps,stages,instr)
                try:
                    g,ys=graph(lambda w:run(a,w,s,t,*p))
                except triton.runtime.errors.OutOfResources:
                    continue
                if all(x.equal(y) for x,y in zip(ref,ys)):
                    best.append((median(bench(g) for _ in range(3)),packed,p))
for _,packed,p in sorted(best)[:3]:
    check()
    bank=[pack(w,p[2]) for w in weights] if packed else weights.unbind()
    g,ys=graph(lambda w:run(a,w,s,t,*p))
    ratios=[]
    for j in range(12):
        a.random_(-127,128)
        s.uniform_(0,.02)
        t.uniform_(0,.02)
        if j==1:s.zero_()
        if j==2:a.fill_(-127)
        if j==3:s.fill_(1.)
        if j%2:
            u,v=bench(base),bench(g)
        else:
            v,u=bench(g),bench(base)
        if not all(x.equal(y) for x,y in zip(ref,ys)):
            break
        ratios.append(v/u)
    else:
        print('verified',m,n,k,packed,p,round(median(ratios),4),round(max(ratios),4))
print('complete',m,n,k)
