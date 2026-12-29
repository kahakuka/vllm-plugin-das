"""Between services, compare six-row MQA against the active two-row K5 kernel."""
from lease import check
check()
from statistics import median
import torch
from vllm.platforms import current_platform
from hcu_vllm_das.mqa_group import run
from mqa6 import run6

def us(fn):
    graph=torch.cuda.CUDAGraph()
    for _ in range(3):
        fn()
    with torch.cuda.graph(graph):
        fn()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples=[]
    for _ in range(5):
        a.record()
        for _ in range(60):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b)*1000/60)
    return round(median(samples),2)

fp8=current_platform.fp8_dtype()
torch.manual_seed(235)
page,length=64,135168
cache=torch.empty(8192,page,132,device='cuda',dtype=torch.uint8)
flat=cache.view(8192,-1)
flat[:,:page*128].view(fp8).copy_(torch.randn((8192,page*128),device='cuda'))
flat[:,page*128:].view(torch.float32).uniform_(0.05,0.2)
print('batch per_row split warps baseline_us six_us exact')
for b in (7,5,6,3,1):
    rows=b*6
    q=torch.randn(b,6,32,128,device='cuda').to(fp8)
    w=torch.randn(rows,32,device='cuda')
    t=torch.randint(8192,(b,length//page),device='cuda',dtype=torch.int32)
    for per_row in (True,False):
        c=torch.arange(122112,122112+(rows if per_row else b),device='cuda',dtype=torch.int32)
        ref=torch.full((rows,length),-999.,device='cuda')
        out=torch.empty_like(ref)
        base=us(lambda:run(q,cache,w,c,t,ref,2,64,128,4,2))
        for warps in (4,8):
            for splits in (128,256,512):
                check()
                out.fill_(-999.)
                cand=us(lambda:run6(q,cache,w,c,t,out,splits,warps))
                print(b,per_row,splits,warps,base,cand,ref.equal(out),flush=True)
