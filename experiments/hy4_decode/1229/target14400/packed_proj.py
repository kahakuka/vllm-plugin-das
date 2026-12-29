"""Test rotating weights with K-slab layouts for the two largest INT8 projections."""
import torch
import triton
import triton.language as tl


@triton.jit
def _mm(A,W,S,T,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,
        BN:tl.constexpr,BK:tl.constexpr,SLAB:tl.constexpr):
    r=tl.program_id(1)*BM+tl.arange(0,BM)
    c=tl.program_id(0)*BN+tl.arange(0,BN)
    i=tl.arange(0,BK)
    a=A+tl.where(r<M,r,0)[:,None]*K+i[None,:]
    w=W+tl.where(c<N,c,0)[:,None]*SLAB+i[None,:]
    acc=tl.full((BM,BN),0,tl.int32)
    for k in range(K//BK):
        if SLAB==BK:
            tile=tl.load(w+k*BK*N)
        else:
            tile=tl.load(w+k*BK)
        acc=tl.dot(tl.load(a+k*BK),tl.trans(tile),acc,out_dtype=tl.int32)
    s=tl.load(S+r,r<M,0.)[:,None]
    t=tl.load(T+c,c<N,0.)[None,:]
    y=acc.to(tl.float32)*(s*t)
    tl.store(Y+r[:,None]*N+c[None,:],y,(r[:,None]<M)&(c[None,:]<N))


def pack(w,bk):
    n,k=w.shape
    return w.view(n,k//bk,bk).transpose(0,1).contiguous()


def run(a,w,s,t,bm,bn,bk,warps,stages,instr):
    m,k=a.shape
    n=t.numel()
    assert tuple(w.shape) in ((k//bk,n,bk),(n,k)) and w.is_contiguous()
    y=a.new_empty((m,n),dtype=torch.bfloat16)
    _mm[(triton.cdiv(n,bn),triton.cdiv(m,bm))](a,w,s,t,y,m,n,k,bm,bn,bk,w.size(-1),
            num_warps=warps,num_stages=stages,matrix_instr_nonkdim=instr)
    return y
