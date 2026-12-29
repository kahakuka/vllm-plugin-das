from lease import check
check()
import torch
from vllm.kernels.vllm_c import rms_norm as rms_op
rms_norm=rms_op.impl_fn
from lightop.quant import per_token_quant_int8
from pair_rms import pair
from statistics import median
torch.manual_seed(188)
def bench(g):
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for i in range(200):g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*5
def native():
    q=rms_norm(x[:,:2048],wq,1.e-5)
    k=rms_norm(x[:,2048:2560],wk,1.e-5)
    return q,k,*per_token_quant_int8(q)
def opt():
    return pair(x,wq,wk)
for m in (48,54,60,66,72):
    check()
    x=torch.randn(m,10816,device='cuda',dtype=torch.bfloat16)[:,:2624]
    wq=torch.randn(2048,device=x.device,dtype=x.dtype)
    wk=torch.randn(512,device=x.device,dtype=x.dtype)
    graphs=[]
    for f in (native,opt):
        for _ in range(5):f()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):out=f()
        graphs.append((g,out))
    for i in range(40):
        x.normal_()
        x[i].zero_()
        for g,_ in graphs:g.replay()
        diff=[(a!=b).sum().item() for a,b in zip(graphs[0][1],graphs[1][1])]
        if any(diff):
            raise RuntimeError((m,i,diff))
    print('verified pair',m,[median(bench(g) for _ in range(5)) for g,_ in graphs])
