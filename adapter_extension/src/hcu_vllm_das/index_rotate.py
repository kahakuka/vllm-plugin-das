"""Rotate directly into token-major storage, retaining native UE8M0 quantization."""
import torch
import triton
import triton.language as tl


@triton.jit
def _index(Q,K,P,C,Y,Z,PS:tl.constexpr,PT:tl.constexpr,QS:tl.constexpr,G:tl.constexpr):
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
        a,r=tl.split(tl.reshape(tl.load(Q+row*(QS-4096)+idx+64).to(c.dtype),(G,32,2)))
        hi=tl.interleave(a*c[None,:]-r*s[None,:],r*c[None,:]+a*s[None,:])
        tl.store(Y+idx,tl.load(Q+row*(QS-4096)+idx))
        tl.store(Y+idx+64,hi)


def run(q,k,w,p,c,g):
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
    y=torch.empty_like(q,memory_format=torch.contiguous_format)
    z=torch.empty_like(k)
    _index[(q.size(0),32//g+1)](q,k,p,c,y,z,*p.stride(),q.stride(0),g,num_warps=1)
    quant,scale=per_token_group_quant_fp8(y.view(-1,128),128,column_major_scales=False,use_ue8m0=True)
    return quant.view_as(q),z,w*scale.view(-1,32)*128**-.5*32**-.5
