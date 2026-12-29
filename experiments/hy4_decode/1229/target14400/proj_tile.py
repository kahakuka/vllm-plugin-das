"""INT8 projection test kernel for row-major weights and per-channel/per-token scales."""
import torch
import triton
import triton.language as tl

@triton.jit
def _proj(A,W,S,T,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
          BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,ORDER:tl.constexpr):
    r=tl.program_id(1)*BM+tl.arange(0,BM)
    c=tl.program_id(0)*BN+tl.arange(0,BN)
    i=tl.arange(0,BK)
    a=A+tl.where(r<M,r,0)[:,None]*K+i[None,:]
    w=W+tl.where(c<N,c,0)[:,None]*K+i[None,:]
    acc=tl.full((BM,BN),0,tl.int32)
    for k in range(K//BK):
        acc=tl.dot(tl.load(a+k*BK),tl.trans(tl.load(w+k*BK)),acc,out_dtype=tl.int32)
    s=tl.load(S+r,r<M,0.)[:,None]
    t=tl.load(T+c,c<N,0.)[None,:]
    x=acc.to(tl.float32)
    if ORDER==0:
        y=x*t*s
    elif ORDER==1:
        y=x*s*t
    else:
        y=x*(s*t)
    tl.store(Y+r[:,None]*N+c[None,:],y,(r[:,None]<M)&(c[None,:]<N))

def run(a,w,s,t,bm,bn,bk,warps,stages,instr,order):
    m,k=a.shape
    n=w.shape[0]
    assert w.shape==(n,k) and k%bk==0 and a.dtype==w.dtype==torch.int8
    assert s.numel()==m and t.numel()==n and s.dtype==t.dtype==torch.float32
    assert a.is_cuda and all(x.is_contiguous() and x.device==a.device for x in [a,w,s,t])
    y=a.new_empty((m,n),dtype=torch.bfloat16)
    _proj[(triton.cdiv(n,bn),triton.cdiv(m,bm))](a,w,s,t,y,m,n,k,bm,bn,bk,order,
            num_warps=warps,num_stages=stages,matrix_instr_nonkdim=instr)
    return y
