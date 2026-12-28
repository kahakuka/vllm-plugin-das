from lease import check
check()
import torch
from flash_mla import flash_mla_sparse_fwd,flash_mla_with_kvcache,get_mla_metadata
torch.manual_seed(16)
dev='cuda'
dtype=torch.bfloat16
cache=torch.randn(2048,64,1,576,dtype=dtype,device=dev)
sink=torch.full((64,),10.,device=dev)
scale=1/192**.5

def elapsed(fn):
    for _ in range(4): fn()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(80): fn()
    end.record()
    end.synchronize()
    return round(start.elapsed_time(end)*1000/80,2)

from head_mla import fused
import time
start=time.monotonic()
cache=cache.view(-1,1,576)
for rows in (32,12,16,24,40):
    q=torch.randn(rows,64,576,dtype=dtype,device=dev)
    ids=torch.randint(122112,(rows,1,2048),device=dev,dtype=torch.int32)
    ref,_,lse=flash_mla_sparse_fwd(q,cache,ids,scale,512,attn_sink=sink)
    for n,d,w,reuse,h in [(128,64,4,True,64),(64,128,4,False,64),(128,64,4,True,32),(128,128,4,False,32),(64,128,2,True,32),(64,128,4,True,32),(128,64,2,False,32),(128,64,4,False,16)]:
        for mw in [1,2,4]:
            check()
            if time.monotonic()-start>65: raise SystemExit('timeout')
            fn=lambda:fused(q,cache,ids,scale,sink,n,d,w,reuse,h,mw)
            try:
                a,m,l=fn()
                err=((a.float()-ref.float()).norm()/ref.float().norm()).item()
                if err>=0.005: raise ValueError("incorrect output")
                print(rows,n,d,w,reuse,h,mw,elapsed(fn),round(err,5),(lse-l).abs().max().item())
            except Exception as exc:
                print(str(exc)[:90])
