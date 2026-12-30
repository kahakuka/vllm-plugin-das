"""Diagnostic fused 64-head D576 attention, one kernel block per group of selected keys."""
import torch
import triton
import triton.language as tl

@triton.jit
def _partial(Q,KV,I,V,M,L,scale, sq, sh, sk, si, size, Counts,
             N:tl.constexpr, D:tl.constexpr, REUSE:tl.constexpr, FORWARD:tl.constexpr):
    p=tl.program_id(0)
    r=p//(2048//N)
    h=tl.arange(0,32)
    col=tl.arange(0,N)
    ids=tl.load(I+r*si+p%(2048//N)*N+col)
    valid=(ids>=0)&(ids<size)
    if Counts is not None:
        valid=valid & (p%(2048//N)*N+col < tl.load(Counts+r))
    k=KV+tl.where(valid,ids,0)[:,None]*sk
    q=Q+r*sq+h[:,None]*sh
    d=tl.arange(0,64)
    logits=tl.dot(tl.load(q+512+d[None,:]),tl.trans(tl.load(k+512+d[None,:])))
    keys=()
    for j in tl.static_range(512//D):
        cols=j*D+tl.arange(0,D)
        kv=tl.load(k+cols[None,:])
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
        idx=i if FORWARD else 512//D-1-i
        cols=idx*D+tl.arange(0,D)
        if REUSE:
            value=keys[i] if FORWARD else keys[512//D-1-i]
        else:
            value=tl.load(k+cols[None,:])
        out=tl.dot(norm,value)
        tl.store(V+p*16384+h[:,None]*512+cols[None,:],out)

def fused(q,kv,ids,scale,sink,n,d,warps,reuse,out,counts=None):
    from .merge2 import _merge2
    rows=q.shape[0]
    parts=2048//n
    v=q.new_empty(rows*parts,32,512)
    m=q.new_empty((rows*parts,32),dtype=torch.float32)
    l=torch.empty_like(m)
    if out is None:
        out=q.new_empty(rows,32,512)
    om,ol=m.new_empty(rows,32),l.new_empty(rows,32)
    _partial[(rows*parts,)](q,kv,ids,v,m,l,scale,q.stride(0),q.stride(1),kv.stride(0),ids.stride(0),
        kv.shape[0],counts,n,d,reuse,rows in (48,54,60,66,72) and d==128,num_warps=warps,num_stages=1,
        matrix_instr_nonkdim=16 if d==128 and rows in (48,54,60,66,72) else 0)
    _merge2[(32,rows,2)](v,m,l,sink,out,om,ol,parts,sink is not None,256,True,num_warps=1)
    return out,om,ol
