"""Pack the 8 gates of a split into one aligned load, keeping all 24 adds in order."""
from pathlib import Path
s=Path('ihc_group.py').read_text()
s=s.replace('tl.store(partial, tl.sum(y * y, axis=0))','tl.store(partial + 8, tl.sum(y * y, axis=0))').replace('partial + 1 + ', 'partial + ')
s=s.replace('    HC_EPS: tl.constexpr,\n):','    HC_EPS: tl.constexpr,\n    WIDTH: tl.constexpr,\n):')
a=s.index('    sum_squares = tl.zeros')
b=s.index('    reciprocal_rms =',a)
s=s[:a]+'''    tl.static_assert(WIDTH == 8 or WIDTH == 16)
    lane = tl.arange(0, WIDTH)
    mixed = tl.zeros((WIDTH,), dtype=tl.float32)
    sum_squares = tl.zeros((), dtype=tl.float32)
    for split_idx in tl.static_range(NUM_SPLITS):
        partial = partial_row + split_idx * PARTIAL_STRIDE
        mixed += tl.load(partial + lane, mask=lane < 9, other=0.)
        if WIDTH == 8:
            sum_squares += tl.load(partial + 8)
    if WIDTH == 16:
        sum_squares = tl.sum(tl.where(lane == 8, mixed, 0.), 0)
        packed, unused = tl.split(tl.trans(tl.reshape(mixed, (2, 8))))
    else:
        packed = mixed
    pre_mix, post_mix = tl.split(tl.trans(tl.reshape(packed, (2, 4))))
''' + s[b:]
s=s.replace('    group=1,','    group=1,\n    width=8,').replace('        HC_EPS=hc_eps,','        HC_EPS=hc_eps,\n        WIDTH=width,')
assert s.count('WIDTH=width')==1
compile(s,'ihc_load.py','exec')
Path('ihc_load.py').write_text(s)
