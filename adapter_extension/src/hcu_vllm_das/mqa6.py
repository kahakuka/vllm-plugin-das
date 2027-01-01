"""K5 candidate. Read one index page for six queries in subgroups of four and two."""
import torch
import triton
import triton.language as tl

@triton.jit
def _six(Q,K,S,W,C,T,O,sqb,sqn,sqh,sk,sw,st,so,
         MAXLEN:tl.constexpr,PAGE:tl.constexpr,SPLIT:tl.constexpr,PER_ROW:tl.constexpr):
    b=tl.program_id(0)
    row=b*6
    if PER_ROW:
        e4=tl.load(C+row+tl.arange(0,4))
        e2=tl.load(C+row+4+tl.arange(0,2))
    else:
        end=tl.load(C+b)
        e4=end-5+tl.arange(0,4)
        e2=end-1+tl.arange(0,2)
    e4=tl.minimum(tl.maximum(e4,0),MAXLEN)
    e2=tl.minimum(tl.maximum(e2,0),MAXLEN)
    limit=tl.maximum(tl.max(e4,0),tl.max(e2,0))
    h4=tl.arange(0,128)
    h2=128+tl.arange(0,64)
    d=tl.arange(0,128)
    q4=tl.load(Q+b*sqb+h4[:,None]//32*sqn+h4[:,None]%32*sqh+d[None,:])
    q2=tl.load(Q+b*sqb+h2[:,None]//32*sqn+h2[:,None]%32*sqh+d[None,:])
    w4=tl.load(W+(row+h4//32)*sw+h4%32).to(tl.float32)
    w2=tl.load(W+(row+h2//32)*sw+h2%32).to(tl.float32)
    for i in tl.range(tl.program_id(1)*64,limit,SPLIT*64):
        col=i+tl.arange(0,64)
        base=tl.load(T+b*st+i//PAGE).to(tl.int64)*sk
        k=tl.load(K+base+col[:,None]%PAGE*128+d[None,:])
        sc=tl.load(S+base//4+PAGE*32+col%PAGE)
        a=tl.maximum(tl.dot(k,tl.trans(q4)),0.)*w4[None,:]
        v=tl.maximum(tl.dot(k,tl.trans(q2)),0.)*w2[None,:]
        y4=tl.sum(tl.reshape(a,(64,4,32)),axis=2)*sc[:,None]
        y2=tl.sum(tl.reshape(v,(64,2,32)),axis=2)*sc[:,None]
        # Ragged TopK only reads valid columns. Full tiles stay inside the workspace.
        if SPLIT==64 and MAXLEN%64==0:
            tl.store(O+col[:,None]+(row+tl.arange(0,4)[None,:])*so,y4,cache_modifier=".cs")
            tl.store(O+col[:,None]+(row+4+tl.arange(0,2)[None,:])*so,y2,cache_modifier=".cs")
        else:
            tl.store(O+col[:,None]+(row+tl.arange(0,4)[None,:])*so,y4,mask=col[:,None]<e4[None,:])
            tl.store(O+col[:,None]+(row+4+tl.arange(0,2)[None,:])*so,y2,mask=col[:,None]<e2[None,:])

def run6(q,kv,w,c,t,out,splits,warps,stages=2):
    b,n,h,d=q.shape
    assert (n,h,d)==(6,32,128) and kv.shape[1]%64==0 and c.numel() in (b,b*n)
    if b in (5, 6, 7, 8):
        _six[(b,splits)](q,kv.view(q.dtype),kv.view(torch.float32),w,c,t,out,
            *q.stride()[:3],kv.stride(0),w.stride(0),t.stride(0),out.stride(0),
            out.shape[1],kv.shape[1],splits,c.numel()==b*n,num_warps=warps,num_stages=3,
            schedule_hint="memory-bound-attention",misched_regpressure=False)
    else:
        _six[(b,splits)](q,kv.view(q.dtype),kv.view(torch.float32),w,c,t,out,
            *q.stride()[:3],kv.stride(0),w.stride(0),t.stride(0),out.stride(0),
            out.shape[1],kv.shape[1],splits,c.numel()==b*n,num_warps=warps,num_stages=stages)
    return out
