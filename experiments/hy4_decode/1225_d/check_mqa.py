from lease import check
check()
import torch,time
from mqa_group import run
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _fp8_paged_mqa_logits_decode_kernel as old
from vllm.platforms import current_platform
fp8=current_platform.fp8_dtype()
torch.manual_seed(235)
def elapsed(fn):
    for _ in range(3): fn()
    a,b=[torch.cuda.Event(enable_timing=True) for i in range(2)]
    a.record()
    for _ in range(50): fn()
    b.record()
    b.synchronize()
    return round(a.elapsed_time(b)*20,2)
start=time.monotonic()
for b in [8,1,12,16]:
    n=4
    rows=b*n
    page=64
    length=135168
    q=torch.randn(b,n,32,128,device='cuda').to(fp8)
    cache=torch.empty(8192,page,132,device='cuda',dtype=torch.uint8)
    flat=cache.view(8192,-1)
    flat[:,:page*128].view(fp8).copy_(torch.randn((8192,page*128),device='cuda'))
    flat[:,page*128:].view(torch.float32).uniform_(0.05,0.2)
    w=torch.randn(rows,32,device='cuda')
    c=torch.arange(122112,122112+rows,device='cuda',dtype=torch.int32)
    t=torch.randint(8192,(b,length//page),device='cuda',dtype=torch.int32)
    ref=torch.zeros(rows,length,device='cuda')
    out=torch.zeros_like(ref)
    splits=1024//rows
    def base():
        old[(rows,splits)](q,flat.view(fp8),flat.view(torch.float32),w,c,t,ref,
            *q.stride()[:3],w.stride(0),flat.stride(0),flat.stride(0)//4,page*32,t.stride(0),
            length,t.shape[1],length,32,128,page,64,splits,n,True,num_warps=4,num_stages=2)
    print('base',rows,elapsed(base),fp8)
    for g in (2,4,1):
        for warps in (2,4,1):
            for s in (128,512,32):
                check()
                if time.monotonic()-start>65: raise SystemExit('timeout')
                out.zero_()
                fn=lambda:run(q,cache,w,c,t,out,g,64,s,warps,2)
                us=elapsed(fn)
                err=(out-ref).abs().max().item()
                print(rows,g,warps,s,us,err)
