"""Between services, compare six-row MQA against the active two-row K5 kernel."""
from lease import check
check()
from statistics import median
import torch
from vllm.platforms import current_platform
from hcu_vllm_das.mqa_group import run
from mqa6 import run6
import sys
edge_test=sys.argv[1:]==['--edges']
if edge_test:
    from mqa_edges import exact6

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
print('batch per_row group split warps stages base_us six_us mismatches max_abs first_mismatch')
for b in ((4,5,3,2,1,6,7) if edge_test else (4,5,3,2,1)):
    rows=b*6
    q=torch.randn(b,6,32,128,device='cuda').to(fp8)
    w=torch.randn(rows,32,device='cuda')
    t=torch.randint(8192,(b,length//page),device='cuda',dtype=torch.int32)
    ref=torch.full((rows,length),-999.,device='cuda')
    out=torch.empty_like(ref)
    for per_row in (True,False):
        options=[(6,128,4,2)]
        if b==4 and not edge_test:
            options += [(6,256,4,2),(2,128,2,2),(2,128,2,1),(2,128,4,1),
                        (2,64,4,2),(2,256,4,2),(2,512,4,2),(6,128,4,1),(6,64,4,1)]
        for group,splits,warps,stages in options:
            check()
            mismatch=0
            max_abs=0.
            first=None
            starts=[122112,122113,122174,122175,122176,122880,123185,123189,0]
            if edge_test:
                starts.extend([1,64,65,8192,8193,16385,135165,135168])
                if b==4:
                    starts.extend(range(122112,122240))
            for start in starts:
                ends=start+torch.arange(b,device='cuda',dtype=torch.int32)*13
                c=ends[:,None]-torch.arange(5,-1,-1,device='cuda',dtype=torch.int32) if per_row else ends[:,None]
                if per_row and start==1 and edge_test:
                    c=torch.randint(0,length+1,(b,6),device='cuda',dtype=torch.int32)
                def old():
                    return run(q,cache,w,c,t,ref,2,64,128,4,2)
                def new():
                    if edge_test:
                        return exact6(q,cache,w,c,t,out)
                    if group==2:
                        return run(q,cache,w,c,t,out,2,64,splits,warps,stages)
                    return run6(q,cache,w,c,t,out,splits,warps,stages)
                ref.fill_(-999.)
                out.fill_(-999.)
                if start==122112:
                    base,cand=us(old),us(new)
                old()
                new()
                diff=ref!=out
                n=diff.sum().item()
                if n:
                    mismatch+=n
                    max_abs=max(max_abs,(ref-out).abs().max().item())
                    if first is None:
                        i,j=diff.nonzero()[0].tolist()
                        first=(start,i,j,ref[i,j].item(),out[i,j].item())
            print(b,per_row,group,splits,warps,stages,base,cand,mismatch,max_abs,first,flush=True)
