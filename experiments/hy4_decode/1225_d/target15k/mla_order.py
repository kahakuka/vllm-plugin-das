"""Interleave six queries per request while retaining all 32 attention partitions."""
import torch
import triton
import triton.language as tl

@triton.jit
def _partial(Q,KV,I,V,M,L,scale, sq, sh, sk, si, size,
             N:tl.constexpr, D:tl.constexpr, REUSE:tl.constexpr, GROUP:tl.constexpr, CACHE:tl.constexpr):
    p=tl.program_id(0)
    # Preserve scratch indices and floating-point order within each block.
    if GROUP > 0:
        local = p % (6*32)
        p = (p // (6*32)) * (6*32) + local // (6*GROUP) * GROUP + local // GROUP % 6 * 32 + local % GROUP
    r=p//(2048//N)
    h=tl.arange(0,32)
    col=tl.arange(0,N)
    ids=tl.load(I+r*si+p%(2048//N)*N+col)
    valid=(ids>=0)&(ids<size)
    k=KV+tl.where(valid,ids,0)[:,None]*sk
    q=Q+r*sq+h[:,None]*sh
    d=tl.arange(0,64)
    logits=tl.dot(tl.load(q+512+d[None,:]),tl.trans(tl.load(k+512+d[None,:],cache_modifier=CACHE)))
    keys=()
    for j in tl.static_range(512//D):
        cols=j*D+tl.arange(0,D)
        kv=tl.load(k+cols[None,:],cache_modifier=CACHE)
        if REUSE:
            keys+=(kv,)
        logits=tl.dot(tl.load(q+cols[None,:]),tl.trans(kv),logits)
    logits=tl.where(valid[None,:],logits*scale,-float('inf'))
    m=tl.max(logits,axis=1)
    exp=tl.exp(logits-tl.where(m==-float('inf'),0.,m)[:,None])
    total=tl.sum(exp,axis=1)
    tl.store(M+p*32+h,m)
    tl.store(L+p*32+h,m+tl.log(total))
    norm=(exp/tl.where(total>0,total,1.)[:,None]).to(tl.bfloat16)
    for i in tl.static_range(512//D):
        idx=512//D-1-i
        cols=idx*D+tl.arange(0,D)
        if REUSE:
            value=keys[512//D-1-i]
        else:
            value=tl.load(k+cols[None,:])
        out=tl.dot(norm,value)
        tl.store(V+p*16384+h[:,None]*512+cols[None,:],out)
