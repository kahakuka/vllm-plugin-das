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

from block_mla import fused
import time
start=time.monotonic()
cache=cache.view(-1,1,576)
for rows in (32,8,48):
    q=torch.randn(rows,64,576,dtype=dtype,device=dev)
    ids=torch.randint(122112,(rows,1,2048),device=dev,dtype=torch.int32)
    ref,_,lse=flash_mla_sparse_fwd(q,cache,ids,scale,512,attn_sink=sink)
    for n in (128,64):
        for d in (64,128):
            for w in (4,8):
                for reuse in (True,False):
                    check()
                    if time.monotonic()-start>65: raise SystemExit('timeout')
                    fn=lambda:fused(q,cache,ids,scale,sink,n,d,w,reuse)
                    a,m,l=fn()
                    err=((a.float()-ref.float()).norm()/ref.float().norm()).item()
                    print(rows,n,d,w,reuse,elapsed(fn),round(err,5),(lse-l).abs().max().item())
