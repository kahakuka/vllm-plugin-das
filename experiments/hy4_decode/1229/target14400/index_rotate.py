"""Interleaved HY4 index rotation with UE8M0 query scaling, original BF16 boundary."""
import torch
import triton
import triton.language as tl


@triton.jit
def _index(Q,K,W,P,C,Y,Z,T,PS:tl.constexpr,PT:tl.constexpr,WS:tl.constexpr,
           LO:tl.constexpr,HI:tl.constexpr,G:tl.constexpr):
    row=tl.program_id(0)
    b=tl.program_id(1)
    d=tl.arange(0,32)
    pair=tl.arange(0,64)
    pos=tl.load(P+row*PT+tl.where(d<30,d%3,0)*PS)
    cs=C+pos*64+d
    c=tl.load(cs)
    s=tl.load(cs+32)
    if b==32//G:
        key_idx=row*128+pair
        u,v=tl.split(tl.reshape(tl.load(K+key_idx+64).to(c.dtype),(32,2)))
        tl.store(Z+key_idx,tl.load(K+key_idx))
        tl.store(Z+key_idx+64,tl.interleave(u*c-v*s,v*c+u*s))
    else:
        h=b*G+tl.arange(0,G)
        idx=(row*32+h)[:,None]*128+pair[None,:]
        a,r=tl.split(tl.reshape(tl.load(Q+idx+64).to(c.dtype),(G,32,2)))
        hi=tl.interleave(a*c[None,:]-r*s[None,:],r*c[None,:]+a*s[None,:])
        hi=hi.to(tl.bfloat16).to(tl.float32)
        lo=tl.load(Q+idx).to(tl.float32)
        peak=tl.max(tl.maximum(tl.abs(lo),tl.abs(hi)),1)
        raw=tl.maximum(peak,1.e-10)*(1.0/HI)
        scale=tl.math.exp2(tl.ceil(tl.log2(raw)))
        tl.store(Y+idx,tl.clamp(lo/scale[:,None],LO,HI).to(Y.dtype.element_ty))
        tl.store(Y+idx+64,tl.clamp(hi/scale[:,None],LO,HI).to(Y.dtype.element_ty))
        weight=tl.load(W+row*WS+h).to(tl.float32)
        tl.store(T+row*32+h,weight*scale*0.08838834764831845*0.1767766952966369)


def run(q,k,w,p,c,g):
    from vllm.model_executor.layers.quantization.utils.fp8_utils import get_fp8_min_max,current_platform
    y=torch.empty_like(q,dtype=current_platform.fp8_dtype())
    z=torch.empty_like(k)
    t=torch.empty(w.shape,device=w.device,dtype=torch.float32)
    _index[(q.size(0),32//g+1)](q,k,w,p,c,y,z,t,*p.stride(),w.stride(0),
                                *get_fp8_min_max(),g,num_warps=1)
    return y,z,t
