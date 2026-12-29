"""Diagnostic fused 64-head D576 attention, one kernel block per group of selected keys."""
import torch
import triton
import triton.language as tl

@triton.jit
def _partial(Q,KV,I,V,M,L,scale, sq, sh, sk, si, size,
             N:tl.constexpr, D:tl.constexpr, REUSE:tl.constexpr, HEADS:tl.constexpr, TILE:tl.constexpr):
    p=tl.program_id(0)
    r=p//(2048//N)
    h=tl.program_id(1)*HEADS+tl.arange(0,HEADS)
    slot=(r*32+(h//TILE)*TILE)*(2048//N)+p%(2048//N)*TILE+h%TILE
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
        tl.store(V+slot[:,None]*512+cols[None,:],out)

@triton.jit
def _merge2(V, M, L, S, O, OM, OL, PARTS: tl.constexpr, SINK: tl.constexpr, BLOCK: tl.constexpr, HEAD_FIRST: tl.constexpr, TILE: tl.constexpr):
    if HEAD_FIRST:
        row = tl.program_id(1)
        head = tl.program_id(0)
    else:
        row = tl.program_id(0)
        head = tl.program_id(1)
    i = (row * PARTS + tl.arange(0, PARTS)) * 32 + head
    m = tl.load(M + i)
    x = tl.where(m == -float('inf'), -float('inf'), tl.load(L + i))
    peak = tl.max(x, 0)
    if SINK:
        sink = tl.load(S + head)
        peak = tl.maximum(peak, sink)
    peak = tl.where(peak == -float('inf'), 0., peak)
    w = tl.exp(x - peak)
    z = tl.sum(w, 0)
    j = row * 32 + head
    if tl.program_id(2) == 0:
        tl.store(OM + j, tl.max(m, 0))
        tl.store(OL + j, tl.where(z > 0, peak + tl.log(z), float('inf')))
    if SINK:
        z += tl.exp(sink - peak)
    cols = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    slot = (row * 32 + (head // TILE) * TILE) * PARTS + tl.arange(0, PARTS) * TILE + head % TILE
    v = tl.load(V + slot[:, None] * 512 + cols[None, :]).to(tl.float32)
    y = tl.sum(tl.where(w[:, None] > 0, v * w[:, None], 0.), 0)
    tl.store(O + j * 512 + cols, tl.where(z > 0, y / z, 0.))
