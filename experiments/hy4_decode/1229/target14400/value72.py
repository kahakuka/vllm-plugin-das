"""Token-major value projection with explicit accumulator order."""
import triton
import triton.language as tl

@triton.jit
def _project(A,W,Y,M:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
             SPLITS:tl.constexpr,INTERLEAVE:tl.constexpr):
    h=tl.program_id(2)
    row=tl.program_id(1)*BM+tl.arange(0,BM)
    col=tl.program_id(0)*BN+tl.arange(0,BN)
    total=tl.full((BM,BN),0.,tl.float32)
    for part in tl.static_range(SPLITS):
        acc=tl.full((BM,BN),0.,tl.float32)
        for step in range(0,512//SPLITS,BK):
            if INTERLEAVE:
                k=part*BK+step*SPLITS+tl.arange(0,BK)
            else:
                k=part*(512//SPLITS)+step+tl.arange(0,BK)
            x=tl.load(A+(row[:,None]*32+h)*512+k[None,:],mask=row[:,None]<M,other=0.)
            w=tl.load(W+(h*512+k[:,None])*256+col[None,:])
            acc=tl.dot(x,w,acc)
        total+=acc
    tl.store(Y+(row[:,None]*32+h)*256+col[None,:],total,mask=row[:,None]<M)


def project(x,w,y,bm,bn,bk,splits,interleave,warps,stages):
    m=x.shape[1]
    assert x.shape==(32,m,512) and w.shape==(32,512,256) and y.shape==(m,32,256)
    assert x.stride()==(512,16384,1) and w.is_contiguous() and y.is_contiguous()
    _project[(256//bn,triton.cdiv(m,bm),32)](x,w,y,m,bm,bn,bk,splits,interleave,
                                              num_warps=warps,num_stages=stages)
    return y
