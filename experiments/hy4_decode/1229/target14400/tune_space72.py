"""Compare offline workspace plans to current GEMM with rotating weights."""
from statistics import median
import torch
import space72
from hcu_adapter.kernels import int8_scaled_mm_cpp as base
from lease import check

def bench(g):
    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    g.replay()
    a.record()
    for _ in range(6):g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/24


def test(n,k):
    m=72
    a=torch.randint(-127,128,(m,k),dtype=torch.int8,device='cuda')
    w=torch.randint(-127,128,(4,n,k),dtype=torch.int8,device='cuda')
    u=torch.rand(m,1,device='cuda')*.01
    t=torch.rand(4,n,1,device='cuda')*.01
    graphs=[]
    for mod in (base,space72):
        y=mod.try_scaled_mm(a,w[0],u,t[0],tune=mod is space72)
        if y is None:
            print('unsupported',n,k)
            return
        assert mod.try_scaled_mm(a,w[0],u,t[0]) is not None
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out=[mod.try_scaled_mm(a,wi,u,ti) for wi,ti in zip(w,t)]
        assert all(y is not None for y in out)
        graphs.append((g,out))
    results=[[],[]]
    for r in range(14):
        check()
        w.random_(-127,128)
        a.random_(-127,128)
        u.uniform_(0,.02)
        t.uniform_(0,.02)
        if r==1:u.zero_()
        if r==2:a.fill_(127)
        if r==3:w.fill_(-127)
        if r==4:t.fill_(1.)
        if r==5:u.fill_(1.)
        for i in (r%2,1-r%2):
            g,y=graphs[i]
            results[i].append(bench(g))
        if not all(x.equal(y) for x,y in zip(graphs[0][1],graphs[1][1])):
            print('inexact',n,k,r)
            return
    b,c=map(median,results)
    print('exact',n,k,round(b,3),round(c,3),round(c/b,4))
torch.manual_seed(3012)
for n,k in [(10816,6144),(6144,8192),(8192,2048),(4096,2048),(12288,2048)]:
    test(n,k)
print('complete workspace')
