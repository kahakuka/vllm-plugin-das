"""Restore two-row pipeline tails when the six rows span different pages."""
import torch
import triton
import triton.language as tl
from hcu_vllm_das.mqa_group import grouped
from .mqa6 import run6


@triton.jit
def _edges(Q,K,S,W,C,T,O,sqb,sqn,sqh,sk,sw,st,so,
           MAXLEN:tl.constexpr,PAGE:tl.constexpr,PER_ROW:tl.constexpr):
    row=tl.program_id(0)*2
    b=row//6
    if PER_ROW:
        ix=tl.arange(0,8)
        ends=tl.load(C+6*b+ix,ix<6,other=0)
        last=tl.max(ends,0)
        pair=tl.maximum(tl.load(C+row),tl.load(C+row+1))
    else:
        last=tl.load(C+b)
        pair=last-4+row%6
    # Pipelining changes FP32 reduction order on the last tile. Re-run only
    # the partitions where sharing key loads changed the number of iterations.
    limit=tl.minimum(tl.maximum(last,0),MAXLEN)
    end=tl.minimum(tl.maximum(pair,0),MAXLEN)
    # Only partitions containing a tile in [ceil(end/64), ceil(limit/64))
    # changed length. Visit each affected partition at most once.
    start=(end+63)//64
    stop=tl.minimum((limit+63)//64,start+128)
    for tile in tl.range(start+tl.program_id(1),stop,tl.num_programs(1)):
        first=tile%128*64
        if first<end:
            grouped(Q,K,S,W,C,T,O,sqb,sqn,sqh,sk,sw,st,so,
                    MAXLEN,PAGE,6,2,64,128,PER_ROW,first)


def exact6(q,kv,w,c,t,out,edge=-1):
    b=q.shape[0]
    # Keep edge corrections on the original two-query partition grid.
    run6(q,kv,w,c,t,out,64 if b in (5,6,7,8) else 128,4,edge=edge)
    _edges[(b*3,4)](q,kv.view(q.dtype),kv.view(torch.float32),w,c,t,out,
        *q.stride()[:3],kv.stride(0),w.stride(0),t.stride(0),out.stride(0),
        out.shape[1],kv.shape[1],c.numel()==b*6,num_warps=4,num_stages=2)
    return out
