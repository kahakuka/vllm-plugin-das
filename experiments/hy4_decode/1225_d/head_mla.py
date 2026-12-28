"""Diagnostic fused 64-head D576 attention, one kernel block per group of selected keys."""
import torch
import triton
import triton.language as tl

@triton.jit
def _partial(Q,KV,I,V,M,L,scale, sq, sh, sk, si, size,
             H:tl.constexpr, N:tl.constexpr, D:tl.constexpr, REUSE:tl.constexpr):
    p=tl.program_id(0)//(64//H)
    r=p//(2048//N)
    h=tl.program_id(0)%(64//H)*H+tl.arange(0,H)
    col=tl.arange(0,N)
    ids=tl.load(I+r*si+p%(2048//N)*N+col)
    valid=(ids>=0)&(ids<size)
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
    tl.store(M+p*64+h,m)
    tl.store(L+p*64+h,m+tl.log(total))
    norm=(exp/tl.where(total>0,total,1.)[:,None]).to(tl.bfloat16)
    for i in tl.static_range(512//D):
        idx=512//D-1-i
        cols=idx*D+tl.arange(0,D)
        if REUSE:
            value=keys[512//D-1-i]
        else:
            value=tl.load(k+cols[None,:])
        out=tl.dot(norm,value)
        tl.store(V+p*32768+h[:,None]*512+cols[None,:],out)

def fused(q,kv,ids,scale,sink,n,d,warps,reuse,h,mw):
    from split_mla import _merge
    rows=q.shape[0]
    parts=2048//n
    v=q.new_empty(rows*parts,64,512)
    m=q.new_empty((rows*parts,64),dtype=torch.float32)
    l=torch.empty_like(m)
    out=q.new_empty(rows,64,512)
    om,ol=m.new_empty(rows,64),l.new_empty(rows,64)
    _partial[(rows*parts*(64//h),)](q,kv,ids,v,m,l,scale,q.stride(0),q.stride(1),kv.stride(0),ids.stride(0),
        kv.shape[0],h,n,d,reuse,num_warps=warps,num_stages=1)
    _merge[(rows,64)](v,m,l,sink,out,om,ol,parts,sink is not None,num_warps=mw)
    return out,om,ol
