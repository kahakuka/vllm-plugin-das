"""Stand in for the masked expert producer with identical writes on both paths."""
import triton
import triton.language as tl


@triton.jit
def fill(X, Y, C):
    e = tl.program_id(0) // 384
    r = tl.program_id(0) % 384
    if r < tl.load(C + e):
        h = tl.arange(0, 2048)
        for j in tl.static_range(3):
            data = tl.load(X + e * 6144 + 2048 * j + h)
            tl.store(Y + (e * 768 + r) * 6144 + 2048 * j + h, data)
