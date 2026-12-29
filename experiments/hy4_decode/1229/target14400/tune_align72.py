"""Compare output-channel alignment on the joined gate using 16 rotating weights."""
import torch
from statistics import median
from lease import check
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm

def bench(g):
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    g.replay()
    a.record()
    for _ in range(10):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/160

def capture(n):
    w=weights[:,:n,:]
    sw=scales[:n]
    assert try_scaled_mm(x,w[0],sx,sw) is not None
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y=[try_scaled_mm(x,t,sx,sw) for t in w.unbind()]
    assert all(v is not None for v in y)
    return g,y

check()
torch.manual_seed(652)
x=torch.empty(72,6144,device='cuda',dtype=torch.int8).random_(-127,128)
sx=torch.rand(72,1,device='cuda')*.01
weights=torch.randint(-127,128,(16,12288,6144),device='cuda',dtype=x.dtype)
weights[:,10816:].zero_()
scales=torch.rand(12288,1,device='cuda')*.02
scales[10816:].zero_()
graphs={n:capture(n) for n in (10816,10880,11008,11264,11520,11776,12288)}
times={n:[] for n in graphs}
for i in range(12):
    check()
    x.random_(-127,128)
    sx.uniform_(0,.02)
    scales[:10816].uniform_(0,.02)
    if i==1:sx.zero_()
    if i==2:x.fill_(127)
    if i==3:sx.fill_(1.)
    for n in list(graphs)[::1 if i%2 else -1]:
        times[n].append(bench(graphs[n][0]))
    for n,(_,ys) in graphs.items():
        assert all(a.equal(b[:,:10816]) for a,b in zip(graphs[10816][1],ys)),(n,i)
for n,values in times.items():
    ratios=[t/u for t,u in zip(values,times[10816])]
    print("verified",n,round(median(values),3),round(median(ratios),5),round(max(ratios),5))
