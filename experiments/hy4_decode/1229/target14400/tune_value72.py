"""Identify the native BF16 summation order before timing matched kernels."""
from statistics import median
import json
from pathlib import Path
import torch
from value72 import project
from lease import check


def timing(g):
    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for i in range(160):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/160


def search(m):
    check()
    torch.manual_seed(729+m)
    x=torch.randn(m,32,512,dtype=torch.bfloat16,device='cuda').transpose(0,1)
    w=torch.randn(32,512,256,dtype=x.dtype,device=x.device)
    def run(cfg):
        y=x.new_empty((m,32,256))
        if cfg is None:
            torch.bmm(x,w,out=y.transpose(0,1))
        else:
            project(x,w,y,*cfg)
        return y
    reference=run(None)
    assert reference.equal(run(None))
    candidates=[None]
    for s,interleave,k in [(1,False,64),(2,False,64),(4,False,64)]+[
            (s,True,k) for s in (2,4) for k in (16,32,64,128)]:
        check()
        mismatch=(run((32,64,k,s,interleave,2,1))!=reference).sum().item()
        print('order',m,s,interleave,k,mismatch)
        if mismatch:
            continue
        for bm,bn,nw in [(32,64,2),(64,64,4),(64,128,4),(16,64,1),(32,128,4)]:
            for stages in (1,2):
                candidates.append((bm,bn,k,s,interleave,nw,stages))
        break
    if len(candidates)==1:
        return
    graphs={}
    for cfg in candidates:
        check()
        if not run(cfg).equal(reference):
            continue
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out=run(cfg)
        graphs[cfg]=g,out,[]
    for j in range(8):
        x.normal_()
        w.normal_()
        if j==6:
            x[:,0].zero_()
            x[:,-1].fill_(-1.)
        ref=run(None)
        for cfg in list(graphs)[::(-1 if j%2 else 1)]:
            g,out,t=graphs[cfg]
            g.replay()
            if not ref.equal(out):
                print('rejected',m,cfg,j)
                del graphs[cfg]
                continue
            t.append(timing(g))
    best,ratio=None,.97
    for cfg,(_,out,t) in graphs.items():
        r=max(median(t[j:j+4])/median(graphs[None][-1][j:j+4]) for j in (0,4))
        print('verified',m,cfg,round(median(t),2),round(r,4))
        if r<ratio:
            best,ratio=cfg,r
    return best

result={m:search(m) for m in (72,54,48,60,66)}
print('selected',result)
Path('value72.tmp').write_text(json.dumps(result))
Path('value72.tmp').replace('value72.json')
