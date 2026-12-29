"""For each BF16 mantissa, compare HIP quantizers with the per-token INT8 wire."""
import ctypes as C
from pathlib import Path
import torch
import torch.distributed as dist

def probe(buf,cap,rank):
    # Each source sends to a unique destination, one row per expert.
    ids=torch.full((24,8),-1,device='cuda',dtype=torch.long)
    ids[:16,0]=torch.arange(16,device='cuda')+16*rank
    x=torch.empty(24,6144,dtype=torch.bfloat16,device='cuda').zero_()
    peaks=(128+torch.arange(16,device=x.device)+rank*16%128).float()/128
    x[:16]=torch.randn_like(x[:16]).clamp(-1,1)*peaks[:,None]
    x[:16,0]=peaks
    w=(ids>=0).float()
    pair,c,h,_,hook=buf.low_latency_dispatch(x,ids,w,cap,256,quant_type=1,quant_group_size=0,return_recv_hook=True)
    hook()
    y=torch.zeros((16,16*cap,6144),device='cuda',dtype=torch.bfloat16)
    _,_,hook=buf.low_latency_combine(y,ids,w,h,return_recv_hook=True)
    hook()
    assert c.eq(1).all()
    def gather(t):
        seq=[torch.empty_like(t,device='cpu') for _ in range(16)]
        dist.all_gather(seq,t.contiguous().cpu())
        return torch.cat(seq).cuda()
    x,p,s,q=map(gather,(x[:16],peaks,pair[1][:,0],pair[0][:,0]))
    if rank==0:
        print('scale differences',int((s.flatten()!=p*(1./127.)).sum()),flush=True)
        err=torch.zeros(9,dtype=torch.int32,device='cuda')
        f=C.CDLL(str(Path('libwire_modes.so').resolve())).test_modes
        f.argtypes=[C.c_void_p]*6
        assert f(*(t.data_ptr() for t in (x,p,s,q,err)),torch.cuda.current_stream().cuda_stream)==0
        print('HIP mode differences',err.tolist(),flush=True)
    dist.barrier()
