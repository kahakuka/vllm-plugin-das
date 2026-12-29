"""Verify both Q results on actual checkpoint weights, TP2 shards, and graph replays."""
from pathlib import Path
import json
import torch
import sys
from statistics import median
from safetensors import safe_open
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
from lightop.quant import per_token_quant_int8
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

m=int(sys.argv[1])
root=Path('/model_copy/Hy4-Channel-INT4-w4a8')
files=json.loads(next(root.glob('*safetensors.index.json')).read_text())['weight_map']
names=sorted(k[:-len('indexer.wq_b.weight')] for k in files if k.endswith('indexer.wq_b.weight'))
assert len(names)==21
def load(name):
    with safe_open(root/files[name],framework='pt',device='cpu') as f:
        return f.get_tensor(name).cuda()
torch.manual_seed(6012+m)
def graph(fun):
    fun()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y=fun()
    return g,y
ratios=[]
for i,name in enumerate(names):
    check()
    x=torch.randn((m,2048),device='cuda',dtype=torch.bfloat16)
    a,s=per_token_quant_int8(x)
    b=load(name+'indexer.wq_b.weight')
    t=load(name+'indexer.wq_b.weight_scale')
    z=load(name+'q_b_proj.weight')
    c=load(name+'q_b_proj.weight_scale')
    for j in range(2):
        y=z.chunk(2)[j]
        u=c.chunk(2)[j]
        w=torch.cat([y,b])
        v=torch.cat([u,t])
        def old():
            p=try_scaled_mm(a,y,s,u)
            d,e=per_token_quant_int8(x)
            return p,try_scaled_mm(d,b,e,t)
        def new():
            result=try_scaled_mm(a,w,s,v)
            return tuple(q.contiguous() for q in result.split((8192,4096),-1))
        g,ref=graph(old)
        h,out=graph(new)
        for k in range(4):
            x.normal_()
            if k==1:x[0].zero_()
            if k==2:x[1].fill_(1e-8)
            d,e=per_token_quant_int8(x)
            a.copy_(d)
            s.copy_(e)
            g.replay()
            h.replay()
            assert all(r.equal(o) for r,o in zip(ref,out)),(i,j,k)
        if i%4==0:
            for step in range(4):
                base,trial=(bench(g),bench(h)) if step%2 else tuple(reversed((bench(h),bench(g))))
                ratios.append(trial/base)
print('verified joint Q',m,len(names)*2,'shards',median(ratios),max(ratios))
