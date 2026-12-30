"""Validate both outputs against the real Core ops in eager and captured execution."""
from statistics import median
import torch
import vllm._C_stable_libtorch
from act36 import run
from lease import check

def reference(x):
    y=x.new_empty((36,2048))
    torch.ops._C.silu_and_mul(y,x)
    q=torch.empty_like(y,dtype=torch.int8)
    s=x.new_empty((36,1),dtype=torch.float32)
    torch.ops._C.dynamic_scaled_int8_quant(q,y,s,None)
    return q,s

def capture(fn):
    fn(x)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out=fn(x)
    return g,out

def timing(g):
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(200):g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*5

check()
torch.manual_seed(7211)
x=torch.randn(36,4096,device='cuda',dtype=torch.bfloat16)
with torch.cuda.stream(torch.cuda.Stream()):
    ref,ys=capture(reference)
    for mode in range(4):
        check()
        fn=lambda z:run(z,mode)
        candidate,out=capture(fn)
        for i in range(128):
            x.normal_().mul_([1.,.05,0.,1.e-7,4.,16.,.5,2.][i%8])
            if i%8==6:x[::2,:2048].mul_(-40.)
            ref.replay()
            candidate.replay()
            diff=[int((u!=v).sum()) for u,v in zip(ys,out)]
            if any(diff):
                print('reject',mode,i,diff)
                break
            if i<8:assert all(a.equal(b) for a,b in zip(reference(x),fn(x)))
        else:
            times=[[],[]]
            for i in range(14):
                for j in (i%2,1-i%2):
                    times[j].append(timing([ref,candidate][j]))
            print('verified act36',mode,'128 inputs, us',*map(median,times))
