"""Estimate rank imbalance on complete MoE steps using same-device intervals."""
from pathlib import Path
import numpy as np
import sys


def summarize(step, old=False):
    stages, loads, rows = ('../logs/skew', '../logs/eload', 512) if old else (
        'logs/stages44_', 'logs/loads44_', 352)
    def stack(prefix):
        return np.stack([np.load(f'{prefix}{rank:02d}_{step:05d}.npy')[:, 1:78]
                         for rank in range(16)], axis=2)
    x, t = stack(loads), stack(stages)
    full = (x.sum(axis=(2, 3)) == rows * 8).all(axis=1)
    # Counters wrap in the same slot order as the expert load ring buffer.
    # Subtract on each card before comparing ranks. Clocks need not share an epoch.
    spans = np.diff(t[..., [8, 9, 10, 11, 12, 14]], axis=-1) / 25000
    valid = full & (spans > 0).all(axis=(1, 2, 3))
    if not valid.any():
        print(step, 'no complete steps')
        return
    spans, x = spans[valid], x[valid]
    dispatch, up, act, down, combine = np.moveaxis(spans, -1, 0)
    compute = up + act + down
    print('step', step, 'samples', len(spans), 'global rows', rows)
    print('ms summed over 77 MoE layers, median across steps')
    print('stage             mean rank    slowest per layer')
    for name, value in [('route+dispatch', dispatch), ('up', up), ('activation', act),
                        ('down', down), ('experts', compute), ('combine+shared', combine),
                        ('MoE', dispatch + compute + combine)]:
        avg = np.median(value.mean(2).sum(1))
        peak = np.median(value.max(2).sum(1))
        print(f'{name:16s} {avg:9.3f} {peak:16.3f}')
    print('within-layer rank correlation with up, down, experts, combine+shared')
    def centered(a):
        return (a - a.mean(2, keepdims=True)).ravel()
    for tile in (1, 16, 32, 64):
        tiles = ((x + tile - 1) // tile).sum(-1)
        values = np.stack(list(map(centered, (tiles, up, down, compute, combine))))
        print('tile', tile, np.corrcoef(values)[0, 1:].round(3).tolist())
    # Sum per layer before taking medians to retain delays at shared barriers.
    print('per-rank expert ms', np.median(compute.sum(1), axis=0).round(2).tolist())


if __name__ == '__main__':
    if sys.argv[1:] == ['--reference']:
        summarize(768, True)
    else:
        for p in sorted(Path('logs').glob('loads44_00_*.npy')):
            step = int(p.stem.split('_')[-1])
            if all(Path(f'logs/{kind}44_{rank:02d}_{step:05d}.npy').exists()
                   for kind in ('loads', 'stages') for rank in range(16)):
                summarize(step)
