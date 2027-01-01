"""Share paged index key loads among successive speculative queries."""
import torch
import triton
import triton.language as tl

@triton.jit
def grouped(Q,K,S,W,C,T,O, sqb,sqn,sqh,sk,sw,st,so,
            MAXLEN:tl.constexpr,PAGE:tl.constexpr,N:tl.constexpr,
            G:tl.constexpr,BLOCK:tl.constexpr,SPLIT:tl.constexpr,PER_ROW:tl.constexpr,FIRST=None):
    row=tl.program_id(0)*G
    b=row//N
    n=row%N
    if PER_ROW:
        end=tl.load(C+row+tl.arange(0,G))
    else:
        end=tl.load(C+b)-N+n+1+tl.arange(0,G)
    end=tl.minimum(tl.maximum(end,0),MAXLEN)
    limit=tl.max(end,0)
    h=tl.arange(0,G*32)
    d=tl.arange(0,128)
    q=tl.load(Q+b*sqb+(n+h[:,None]//32)*sqn+h[:,None]%32*sqh+d[None,:])
    w=tl.load(W+(row+h//32)*sw+h%32).to(tl.float32)
    initial=tl.program_id(1)*BLOCK if FIRST is None else FIRST
    for i in tl.range(initial,limit,SPLIT*BLOCK):
        col=i+tl.arange(0,BLOCK)
        page=tl.load(T+b*st+i//PAGE).to(tl.int64)
        base=page*sk
        k=tl.load(K+base+col[:,None]%PAGE*128+d[None,:])
        sc=tl.load(S+base//4+PAGE*32+col%PAGE)
        logits=tl.maximum(tl.dot(k,tl.trans(q)),0.)*w[None,:]
        y=tl.sum(tl.reshape(logits,(BLOCK,G,32)),axis=2)*sc[:,None]
        tl.store(O+col[:,None]+(row+tl.arange(0,G)[None,:])*so,y,mask=col[:,None]<end[None,:])

def run(q,kv,w,c,t,out,g,block,splits,warps,stages):
    b,n,h,d=q.shape
    assert h==32 and d==128 and n%g==0 and kv.shape[1]%block==0
    assert t.shape[1]*kv.shape[1]>=out.shape[1]
    grouped[(b*n//g,splits)](q,kv.view(q.dtype),kv.view(torch.float32),w,c,t,out,
        *q.stride()[:3],kv.stride(0),w.stride(0),t.stride(0),out.stride(0),
        out.shape[1],kv.shape[1],n,g,block,splits,c.numel()==b*n,
        num_warps=warps,num_stages=stages)
    return out

def paged(q,kv,w,c,t,length,**kw):
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_fp8_paged_mqa_logits_triton
    from vllm.v1.worker.workspace import current_workspace_manager
    from vllm.logger import init_logger
    b,n,h,d=q.shape
    if (n!=6 or (h,d)!=(32,128) or kv.shape[1]%64 or kv.element_size()!=1
        or not kv.is_contiguous() or t.shape[1]*kv.shape[1]<length or t.stride(1)!=1
        or q.stride(-1)!=1 or c.numel() not in (b,b*n) or w.stride(-1)!=1):
        if n==6: init_logger("vllm.hy4.mqa").info_once(f"HY4 MQA fallback {q.shape} {kv.shape} {kv.stride()} {w.stride()} {c.shape} {t.shape} {length}")
        return rocm_fp8_paged_mqa_logits_triton(q,kv,w,c,t,length)
    init_logger('vllm.hy4.mqa').info_once('HY4 grouped index MQA active')
    out,=current_workspace_manager().get_simultaneous(((b*n,length),torch.float32))
    if b in (3, 4, 5, 6, 7, 8):
        from .mqa_edges import exact6
        init_logger('vllm.hy4.mqa').info_once(f'HY4 K5 exact6 active b={b}')
        edge = getattr(t, "_hy4_edge", -1)
        if edge >= 0:
            init_logger('vllm.hy4.mqa').info_once('HY4 K5 split boundary active')
        return exact6(q,kv,w,c.contiguous(),t,out,edge=edge)
    return run(q,kv,w,c.contiguous(),t,out,2,64,128,4,2)
