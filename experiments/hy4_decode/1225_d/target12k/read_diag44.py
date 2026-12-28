"""Summarize synchronized TP2/DP8 samples. Keep only full 88-request steps."""
import numpy as np
from pathlib import Path

def summarize(step):
    def read(kind, rank):
        return np.load(f'logs/{kind}44_{rank:02d}_{step:05d}.npy')
    loads = np.stack([read('loads', r)[:, 1:78] for r in range(16)], axis=2)
    full = (loads.sum(axis=(2, 3)) == 352 * 8).all(axis=1)
    x = loads[full]
    if not len(x):
        return
    print(step, len(x), 'full steps, peak tiles per layer',
          [round(float(np.ceil(x / n).sum(-1).max(-1).mean()), 2) for n in (16, 32, 64)])
    names = ['target head+sampling', 'prepare', 'embed', 'DFly forward',
             'correct1', 'sample1', 'correct2', 'sample2', 'correct3', 'sample3', 'finish']
    stages = []
    for r in range(16):
        t = read('stages', r)[full].astype(float) / 25000
        points = np.column_stack((t[:, 77, 15], t[:, 78, 1:11], t[:, 78, 0]))
        spans = np.diff(points, axis=1)
        ok = (spans >= 0).all(axis=1) & (spans.sum(axis=1) < 100)
        if np.any(ok):
            stages.append(np.median(spans[ok], axis=0))
    print('ranks with complete draft timing', len(stages))
    if stages:
        print('median ms', dict(zip(names, np.median(stages, axis=0).round(4).tolist())))

if __name__ == '__main__':
    for p in sorted(Path('logs').glob('loads44_00_*.npy')):
        step = int(p.stem.split('_')[-1])
        if all(Path(f'logs/{kind}44_{rank:02d}_{step:05d}.npy').exists()
               for kind in ('loads', 'stages') for rank in range(16)):
            summarize(step)
