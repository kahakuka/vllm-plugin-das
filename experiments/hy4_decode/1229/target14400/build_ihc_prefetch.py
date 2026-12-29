"""Preload residuals and vectorize the fixed-order 24-way iHC gate reduction."""
from pathlib import Path

src=Path('ihc_group.py').read_text()
src=src.replace('    HC_EPS: tl.constexpr,','    HC_EPS: tl.constexpr,\n    PRELOAD: tl.constexpr,\n    VECTOR: tl.constexpr,')
a=src.index('    sum_squares = tl.zeros')
b=src.index('    reciprocal_rms =',a)
pre='''    y_row = y_ptr + token_idx * K_TOTAL
    early = ()
    for block in tl.static_range(PRELOAD):
        idx = block * BLOCK_D + tl.arange(0, BLOCK_D)
        for channel in tl.static_range(4):
            early += (tl.load(y_row + channel * HIDDEN_SIZE + idx),)
    tl.static_assert(NUM_SPLITS == 24 and HIDDEN_SIZE == 3 * BLOCK_D)
'''
vec='''    if VECTOR:
        sum_squares = tl.zeros((), dtype=tl.float32)
        gates = tl.zeros((8,), dtype=tl.float32)
        for block in tl.static_range(3):
            ptr = partial_row + block * 8 * PARTIAL_STRIDE
            offsets = tl.arange(0, 8)[:, None] * PARTIAL_STRIDE + 1 + tl.arange(0, 8)[None, :]
            values = tl.load(ptr + offsets)
            seq = tl.trans(tl.reshape(values, (2, 2, 2, 8)), 3, 2, 1, 0)
            a, b = tl.split(seq)
            aa, ab = tl.split(a)
            ba, bb = tl.split(b)
            g0, g1 = tl.split(aa)
            g2, g3 = tl.split(ab)
            g4, g5 = tl.split(ba)
            g6, g7 = tl.split(bb)
            gates = gates + g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7
            for i in tl.static_range(8):
                sum_squares += tl.load(ptr + i * PARTIAL_STRIDE)
        pre_mix, post_mix = tl.split(tl.trans(tl.reshape(gates, (2, 4))))
    else:
'''
src=src[:a]+pre+vec+''.join('    '+s if s.strip() else s for s in src[a:b].splitlines(True))+src[b:]
a=src.index('            channel = tl.load(')
b=src.index('            gate = tl.sum',a)
src=src[:a]+'''            if hidden_block_idx < PRELOAD:
                val = early[hidden_block_idx * 4 + channel_idx]
            else:
                val = tl.load(y_row + channel_idx * HIDDEN_SIZE + offsets)
            channel = val.to(tl.float32)
'''+src[b:]
src=src.replace('    group=1,','    group=1,\n    preload=0,\n    vector=False,').replace('        HC_EPS=hc_eps,','        HC_EPS=hc_eps,\n        PRELOAD=preload,\n        VECTOR=vector,')
src=src.replace('for channel in tl.static_range(4):','for c in tl.static_range(4):').replace('y_row + channel * HIDDEN_SIZE + idx','y_row + c * HIDDEN_SIZE + idx')
compile(src,'ihc_prefetch.py','exec')
Path('ihc_prefetch.py').write_text(src)
s=Path('tune_ihc_load.py').read_text().replace('from ihc_load','from ihc_prefetch')
s=s[:s.index('opts=[')]+'''opts=[(12,group,p,v) for p in range(4) for v in (True,False) if v or p]
'''+s[s.index('scores='):]
Path('tune_ihc_prefetch.py').write_text(s)
