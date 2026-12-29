import triton
import triton.language as tl

@triton.jit
def fill(X,Y,C,M:tl.constexpr):
    e = tl.program_id(0) // 384
    r = tl.program_id(0) % 384
    if r < tl.load(C + e):
        h = tl.arange(0, 2048)
        for j in tl.static_range(3):
            data = tl.load(X + e * 6144 + 2048 * j + h)
            tl.store(Y + (e * M + r) * 6144 + 2048 * j + h, data)

@triton.jit
def fill_tokens(X,Y,C,M:tl.constexpr,Q):
    e = tl.program_id(0) // 384
    r = tl.program_id(0) % 384
    if r < tl.load(C+e):
        h = tl.arange(0,2048)
        for j in tl.static_range(3):
            v = tl.load(X + e*6144 + 2048*j+h).to(tl.float32)
            q = tl.load(Q + (e*M+r)*6144 + 2048*j+h).to(tl.float32)
            tl.store(Y + (e*M+r)*6144 + 2048*j+h,v+q/32.)
