from lease import check
check()
import torch
from lightop.fuse_topk_transform import topk_transform_ragged_v2
from vllm import _custom_ops as ops
torch.manual_seed(16)
def elapsed(fn):
    for i in range(3): fn()
    a,b=[torch.cuda.Event(enable_timing=True) for i in range(2)]
    a.record()
    for _ in range(30): fn()
    b.record()
    b.synchronize()
    return round(a.elapsed_time(b)*1000/30,1)
for n in [4,16,32,48,64,80]:
    check()
    x=torch.randn((n,135168),device='cuda')
    ends=torch.arange(122112,122112+n,dtype=torch.int32,device='cuda')
    off=torch.zeros_like(ends)
    cols=torch.arange(x.shape[1],device='cuda')[None,:]
    a=torch.empty((n,2048),device='cuda',dtype=torch.int32)
    b=torch.empty_like(a)
    def base(): ops.top_k_per_row_decode(x,1,ends,a,n,x.stride(0),1,2048)
    def ragged(): topk_transform_ragged_v2(x,ends,out_indices=b,out_offsets=off)
    for mode in ['random','ties','short']:
        if mode=='ties': x.zero_()
        if mode=='short': ends[:4]=torch.tensor([0,1,2047,2048],device='cuda')
        t0,t1=elapsed(base),elapsed(ragged)
        ref=x.masked_fill(cols>=ends[:,None],-torch.inf).topk(2048).values
        v=x.gather(1,b.clamp(min=0).long()).masked_fill(b<0,-torch.inf).sort(descending=True).values
        assert v.equal(ref) and (b<ends[:,None]).all()
        ids=b.sort().values
        assert ((ids[:,1:]!=ids[:,:-1])|(ids[:,1:]==-1)).all()
        print(n,mode,t0,t1,'same-set',ids.equal(a.sort().values))
