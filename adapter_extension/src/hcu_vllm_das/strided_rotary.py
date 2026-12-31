"""Decode HY4 interleaved M-RoPE directly in the strided query and key views."""
import triton
import triton.language as tl


@triton.jit
def _rotate(Q,K,P,C,QS:tl.constexpr,KS:tl.constexpr,PS:tl.constexpr,PT:tl.constexpr,
            NEOX:tl.constexpr,G:tl.constexpr,LOCAL:tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    d = tl.arange(0,32)
    # The [12, 10, 10] interleave uses time for the last two pairs.
    axis = tl.where(d < 30, d % 3, 0)
    # A full-head query takes two 32-head blocks. Keys still cover both ranks.
    token = row
    if LOCAL >= 0:
        token = tl.where(block == 32 // G, row, row // 2 + LOCAL * (tl.num_programs(0) // 2))
    pos = tl.load(P + axis*PS + token*PT)
    cs = C + pos*64 + d
    c = tl.load(cs)
    s = tl.load(cs+32)
    if block == 32//G:
        x = K + row*KS
        if NEOX:
            ka = tl.load(x+d).to(c.dtype)
            kb = tl.load(x+d+32).to(c.dtype)
            tl.store(x+d,ka*c-kb*s)
            tl.store(x+d+32,kb*c+ka*s)
        else:
            t = tl.arange(0,64)
            ka,kb = tl.split(tl.reshape(tl.load(x+t).to(c.dtype),(32,2)))
            tl.store(x+t,tl.interleave(ka*c-kb*s,kb*c+ka*s))
    else:
        h = block*G+tl.arange(0,G)
        z = Q + row*QS + h[:,None]*256
        if NEOX:
            a = tl.load(z+d[None,:]).to(c.dtype)
            b = tl.load(z+d[None,:]+32).to(c.dtype)
            tl.store(z+d[None,:],a*c[None,:]-b*s[None,:])
            tl.store(z+d[None,:]+32,b*c[None,:]+a*s[None,:])
        else:
            t = tl.arange(0,64)
            a,b = tl.split(tl.reshape(tl.load(z+t[None,:]).to(c.dtype),(G,32,2)))
            tl.store(z+t[None,:],tl.interleave(a*c[None,:]-b*s[None,:],b*c[None,:]+a*s[None,:]))


def rotate(q,k,p,cache,neox,g,local=-1):
    # Preserve two query heads per wave for the interleaved BF16 rotation.
    warps = 1
    if g == 2 and not neox and q.size(0) in (72, 78, 84, 90):
        g, warps = 8, 4
    _rotate[(q.size(0),32//g+1)](q,k,p,cache,q.stride(0),k.stride(0),
                                  *p.stride(),neox,g,local,num_warps=warps)
