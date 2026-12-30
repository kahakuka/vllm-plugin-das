"""Compare HIP quantization forms with Core across every normal BF16 mantissa."""
import ctypes as C
from pathlib import Path
import torch
import vllm._C_stable_libtorch
from lease import check

check()
torch.manual_seed(7301)
f=C.CDLL(str(Path('libwire_modes.so').resolve())).test_modes
f.argtypes=[C.c_void_p]*6
for width in (2048,6144):
    err=torch.zeros(9,dtype=torch.int32,device='cuda')
    scales=[0,0]
    for exponent in (-60,-24,-8,-1,0,1,4,8,16,60):
        p=(128+torch.arange(256,device='cuda')%128).float()*(2.**(exponent-7))
        x=torch.rand(256,width,device='cuda').mul_(2).sub_(1).mul_(p[:,None]).bfloat16()
        x[:,0]=p
        x[:,1]=-p*.5
        x[:,2]=p*.5
        q=torch.empty_like(x,dtype=torch.int8)
        s=x.new_empty((256,1),dtype=torch.float32)
        torch.ops._C.dynamic_scaled_int8_quant(q,x,s,None)
        scales[0]+=int((s.flatten()!=p.double().div(127).float()).sum())
        scales[1]+=int((s.flatten()!=p*(1./127.)).sum())
        if width==2048:
            x=x.repeat(1,3)
            q=q.repeat(1,3)
        assert f(*(t.data_ptr() for t in (x,p,s,q,err)),torch.cuda.current_stream().cuda_stream)==0
    print('Core',width,'scale errors div/mul',scales,'HIP errors',err.tolist())
