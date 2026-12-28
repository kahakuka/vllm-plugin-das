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
for n,sp in ((4,32),(8,32),(12,32),(16,16),(24,16),(32,16)):
    q=torch.randn(n,64,576,dtype=dtype,device=dev)
    ids=torch.randint(122112,(n,1,2048),device=dev,dtype=torch.int32)
    sizes=torch.linspace(0,2048,n,device=dev,dtype=torch.int32)
    ids[torch.arange(2048,device=dev)[None,None,:]>=sizes[:,None,None]]= -1
    kv=cache.view(-1,1,576)
    for s in (sink,None,torch.randn_like(sink)*5):
        ref,rm,rl=flash_mla_sparse_fwd(q,kv,ids,scale,512,attn_sink=s)
        o,m,l=fused(q,kv,ids,scale,s,64,128,4,False,64,2) if n<=8 else fused(q,kv,ids,scale,s,128,64,4,True,32,2) if n<=12 else fused(q,kv,ids,scale,s,128,64,4,True,64,1)
        diff=(o.float()-ref.float()).abs()
        rel=(diff.norm()/ref.float().norm()).item()
        print(n,sp,rel,diff.max().item(),m[0,0].item(),rm[0,0].item(),l[0,0].item(),rl[0,0].item(),
              (m[1:]-rm[1:]).abs().max().item(),(l[1:]-rl[1:]).abs().max().item())
        assert rel<0.005 and o.isfinite().all() and not o[0].count_nonzero()
