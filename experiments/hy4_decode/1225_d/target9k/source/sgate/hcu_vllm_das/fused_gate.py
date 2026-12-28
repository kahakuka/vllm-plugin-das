"""Combine HY4's elementwise BF16 sigmoid and multiply for strided gate rows."""
import torch
import triton
import triton.language as tl

@triton.jit
def _gate(A,G,Y,STRIDE:tl.constexpr,BLOCK:tl.constexpr):
    idx=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(A+idx).to(tl.float32)
    g=tl.load(G+(idx//8192)*STRIDE+idx%8192).to(tl.float32)
    s=tl.div_rn(1.,1.+tl.exp(-g)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+idx,x*s)

def gate(x,g):
    if not (x.dtype==g.dtype==torch.bfloat16 and x.ndim==2 and x.shape==g.shape
            and x.shape[1]==8192 and x.is_contiguous() and g.stride(1)==1 and x.numel()):
        return x*torch.sigmoid(g)
    y=torch.empty_like(x)
    _gate[(x.numel()//1024,)](x,g,y,g.stride(0),1024,num_warps=4)
    return y
