"""Fixed 2048 + 512 RMSNorm with Q activation quantization for gfx938."""
import ctypes
from functools import cache
from pathlib import Path
import torch

@cache
def _apply():
    fn=ctypes.CDLL(str((Path(__file__).resolve().parents[2] if __package__ else Path(__file__).resolve().parent)/'libpair_rms.so')).apply
    fn.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*2+[ctypes.c_void_p]
    fn.restype=ctypes.c_int
    return fn

def pair(x,wq,wk):
    rows=x.shape[0]
    assert x.shape==(rows,2624) and x.stride(1)==1 and x.stride(0)%8==0
    assert wq.shape==(2048,) and wk.shape==(512,) and wq.is_contiguous() and wk.is_contiguous()
    assert all(a.dtype==torch.bfloat16 and a.device==x.device and a.data_ptr()%16==0 for a in (x,wq,wk))
    q=x.new_empty((rows,2048))
    k=x.new_empty((rows,512))
    data=torch.empty_like(q,dtype=torch.int8)
    s=q.new_empty((rows,1),dtype=torch.float32)
    err=_apply()(*(a.data_ptr() for a in (x,wq,wk,q,k,data,s)),rows,x.stride(0),torch.cuda.current_stream(x.device).cuda_stream)
    if err:
        raise RuntimeError(f'pair_rms error {err}')
    return q,k,data,s
