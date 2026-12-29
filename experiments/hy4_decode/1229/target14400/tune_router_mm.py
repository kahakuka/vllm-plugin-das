"""Time exact FP32 HY4 gate products, including BF16 input conversion."""
from statistics import median
import torch
from lease import check

def time_graph(g):
    for _ in range(8):
        g.replay()
    a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(100):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*10

def probe(m):
    x=torch.empty(m,6144,device='cuda',dtype=torch.bfloat16)
    w=torch.empty(256,6144,device='cuda')
    wt=torch.empty(6144,256,device='cuda')
    def run(n,transpose):
        a=x.float()
        if n>m:
            a=torch.nn.functional.pad(a,(0,0,0,n-m))
        return torch.mm(a,wt if transpose else w.T)[:m]
    variants={}
    for n in sorted({m,32,36,40,48,64,80,96,128}):
        if n<m:continue
        for tr in (False,True):
            run(n,tr)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y=run(n,tr)
            variants[n,tr]=(g,y)
    for seed in range(24):
        x.normal_()
        w.normal_(std=0.02)
        if seed%4==0:
            x[:,::2]=0
        if seed%4==1:
            w[::8,:]=w[1::8,:]
        wt.copy_(w.T)
        ref=torch.nn.functional.linear(x.float(),w)
        for key,(g,y) in list(variants.items()):
            g.replay()
            if not y.equal(ref):
                del variants[key]
    assert (m,False) in variants
    times={k:[] for k in variants}
    for i in range(7):
        for key in list(variants)[::(-1)**i]:
            times[key].append(time_graph(variants[key][0]))
    print('exact',m,{k:round(median(t),3) for k,t in times.items()})

check()
torch.manual_seed(2026)
with torch.cuda.stream(torch.cuda.Stream()):
    for m in (30,33,36):
        probe(m)
print('verified FP32 router over 24 inputs per size')
