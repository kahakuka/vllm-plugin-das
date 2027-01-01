"""Token-major value projection with explicit accumulator order."""
import torch
import triton

_seen=set()
import triton.language as tl

@triton.jit
def _project(A,W,Y,G,M:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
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
    if G is not None:
        g = tl.load(G + row[:,None]*10816 + h*256 + col[None,:],mask=row[:,None]<M,other=0.).to(tl.float32)
        sig = tl.div_rn(1., 1. + tl.exp(-g)).to(tl.bfloat16).to(tl.float32)
        total = total.to(tl.bfloat16).to(tl.float32) * sig
    tl.store(Y+(row[:,None]*32+h)*256+col[None,:],total,mask=row[:,None]<M)


def project(x,w,y,bm,bn,bk,splits,interleave,warps,stages):
    m=x.shape[1]
    assert x.shape==(32,m,512) and w.shape==(32,512,256) and y.shape==(m,32,256)
    assert x.stride()==(512,16384,1) and w.is_contiguous() and y.is_contiguous()
    _project[(256//bn,triton.cdiv(m,bm),32)](x,w,y,None,m,bm,bn,bk,splits,interleave,
                                              num_warps=warps,num_stages=stages)
    return y


def try_project(x, w, out, layer):
    m=x.shape[1]
    if not (m in (54,60,66,72,78,84,90) and x.shape==(32,m,512)
            and w.shape==(32,512,256) and out.shape==(m,32,256)
            and x.stride()==(512,16384,1) and w.is_contiguous() and out.is_contiguous()
            and x.is_cuda and x.dtype==w.dtype==out.dtype==torch.bfloat16):
        return False
    cfg=(32,64,64,1,False,2,2) if m<=60 else (32,128,64,1,False,4,2)
    if m == 60:
        cfg=(64,64,128,1,False,4,2)
    g = getattr(layer, "_value_gate", None)
    if g is not None:
        assert g.shape == (m,8192) and g.stride() == (10816,1)
        capturing = torch.cuda.is_current_stream_capturing()
        checked = getattr(layer, "_value_checked", ())
        if capturing or m not in checked:
            assert not capturing or m in checked
            dst = out if capturing else torch.empty_like(out)
            _project[(2,3,32)](x,w,dst,g,m,32,128,64,1,False,
                                num_warps=4,num_stages=2,misched_regpressure=False)
            if capturing:
                layer._value_gated = True
                return True
            from ..fused_gate import gate
            from ..gate72 import quant
            project(x,w,out,*cfg)
            if not torch.equal(dst.view(m,8192), gate(out.view(m,8192),g)):
                raise RuntimeError("HY4 value gate mismatch")
            if not all(a.equal(b) for a,b in zip(quant(dst.view(m,8192),None,8),quant(out.view(m,8192),g,8))):
                raise RuntimeError("HY4 gated quantization mismatch")
            layer._value_checked = (*checked,m)
            if m not in _seen:
                print("HY4 fused value gate verified",m,flush=True)
    if g is None or m in checked:
        project(x,w,out,*cfg)
    if m not in _seen:
        if torch.cuda.is_current_stream_capturing():
            print('HY4 V projection captured',m,flush=True)
        else:
            ref=torch.empty_like(out)
            torch.bmm(x,w,out=ref.transpose(0,1))
            assert torch.equal(out,ref)
            print('HY4 V projection verified',m,flush=True)
        _seen.add(m)
    return True
