"""Measure full-vocabulary projection on the actual K5 verify and draft rows."""
import sys
from statistics import median
import torch
import triton
from lease import check
sys.path.insert(0,'joint72/vllm/model_executor/layers')
from hy4_head import project

def capture(params):
    y=project(a,w,*params)
    if not torch.equal(y,reference):
        return None
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=project(a,w,*params)
    return graph,y

def bench(g):
    start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    g.replay()
    start.record()
    for _ in range(12):
        g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*1000/12

check()
m=int(sys.argv[1])
assert m in (12,60,66,72)
torch.manual_seed(1230+m)
w=torch.randn(60416,6144,dtype=torch.bfloat16,device='cuda')
a=torch.randn(m,6144,dtype=w.dtype,device=w.device)
base=(16 if m==12 else 64,64,128,2,1)
reference=torch.mm(a,w.T,out_dtype=torch.float32)
cases={base:capture(base)}
assert cases[base] is not None
for bm in ((128,64,32) if m>16 else (16,)):
    for bn in (32,64,128):
        for bk in (64,128):
            for warps in (2,4,8):
                check()
                if bm*bn>4096*warps or bm*bn<128*warps:
                    continue
                params=(bm,bn,bk,warps,1)
                if params in cases:continue
                try:
                    result=capture(params)
                except triton.runtime.errors.OutOfResources:
                    continue
                if result is not None:cases[params]=result
scores={p:[] for p in cases}
for i in range(8):
    check()
    a.normal_()
    if i==3:w.normal_()
    if i==4:a[0].zero_()
    if i==5:a.mul_(16)
    reference=torch.mm(a,w.T,out_dtype=torch.float32)
    for p in list(cases)[::1 if i%2==0 else -1]:
        graph,y=cases[p]
        graph.replay()
        if not torch.equal(y,reference):
            del cases[p]
            continue
        if i<6:scores[p].append(bench(graph))
assert base in cases
best=min(cases,key=lambda p:median(scores[p]))
for p in cases:
    print('exact',m,p,round(median(scores[p]),3))
print('verified',m,best,median(scores[best]),median(scores[base]),max(x/y for x,y in zip(scores[best],scores[base])))
