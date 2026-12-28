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

for n in (32,4,16,48,64):
    check()
    q=torch.randn(n,64,576,dtype=dtype,device=dev)
    ids=torch.randint(122112,(n,1,2048),device=dev,dtype=torch.int32)
    def orig():
        return flash_mla_sparse_fwd(q,cache.view(-1,1,576),ids,scale,512,attn_sink=sink)
    ref,_,lse=orig()
    print('base',n,elapsed(orig))
    from split_mla import split
    for sp in (2,4,8,16):
        def test():
            return split(q,cache.view(-1,1,576),ids,scale,sink,None,None,sp)
        o,m,l=test()
        dt=elapsed(test)
        diff=(o.float()-ref.float()).abs()
        print('split',sp,dt,'max',round(diff.max().item(),5),'rel',round((diff.norm()/ref.float().norm()).item(),5),
                    'lse',round((l-lse).abs().max().item(),5))
