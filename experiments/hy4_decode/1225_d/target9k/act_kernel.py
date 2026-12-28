import triton, triton.language as tl



@triton.jit
def _value(gate, up):
    gate = tl.minimum(gate.to(tl.float32), 10.0)
    up = tl.minimum(tl.maximum(up.to(tl.float32), -10.0), 10.0)
    # Match native __builtin_amdgcn_exp2f and its explicit FP32 log2(e).
    ex = tl.exp2(-gate * 1.4426950408889634)
    activated = tl.div_rn(gate, 1.0 + ex).to(tl.bfloat16).to(tl.float32)
    return (activated * up).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _int8_rne(value, inverse):
    # Saturating signed RNE, matching native nearbyint -> saturate -> INT8.
    rounded = tl.inline_asm_elementwise(
        "v_rndne_f32 $0, $1", constraints="=v,v", args=[value * inverse],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    return tl.minimum(tl.maximum(rounded, -128.0), 127.0).to(tl.int8)


@triton.jit
def _quantize(X, Q, S, COUNTS, T: tl.constexpr, COUNT_STRIDE: tl.constexpr,
              PARALLEL: tl.constexpr = 32):
    expert = tl.program_id(0)
    row = tl.program_id(1)
    end = tl.load(COUNTS + expert * COUNT_STRIDE)
    cols = tl.arange(0, 2048)
    while row < end:
        offset = (expert * T + row) * 4096
        value = _value(tl.load(X + offset + cols),
                       tl.load(X + offset + 2048 + cols))
        amax = tl.maximum(tl.max(tl.abs(value), 0), 1.e-10)
        scale = tl.div_rn(amax, 127.)
        inverse = tl.div_rn(127., amax)
        tl.store(Q + (expert * T + row) * 2048 + cols, _int8_rne(value, inverse))
        tl.store(S + expert * T + row, scale)
        row += PARALLEL


@triton.jit
def _compact(X, Q, S, COUNTS, T: tl.constexpr, COUNT_STRIDE: tl.constexpr,
              PARALLEL: tl.constexpr = 32):
    local = tl.program_id(0)
    ids = tl.arange(0, 16)
    counts = tl.load(COUNTS + ids * COUNT_STRIDE)
    ends = tl.sum(tl.where(ids[None,:] <= ids[:,None], counts[None,:], 0), 1)
    end = tl.sum(counts, 0)
    cols = tl.arange(0, 2048)
    while local < end:
        done = ends <= local
        expert = tl.sum(done.to(tl.int32), 0)
        row = local - tl.sum(tl.where(done, counts, 0), 0)
        offset = (expert * T + row) * 4096
        value = _value(tl.load(X + offset + cols),
                       tl.load(X + offset + 2048 + cols))
        amax = tl.maximum(tl.max(tl.abs(value), 0), 1.e-10)
        scale = tl.div_rn(amax, 127.)
        inverse = tl.div_rn(127., amax)
        tl.store(Q + (expert * T + row) * 2048 + cols, _int8_rne(value, inverse))
        tl.store(S + expert * T + row, scale)
        local += PARALLEL


