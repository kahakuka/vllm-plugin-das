"""Compare complete decode steps over time. Only subtract same-device counters."""
from pathlib import Path
import numpy as np

import sys

root = Path(sys.argv[1]) if sys.argv[1:] else Path('logs/profile48')
print('block full target index mla attn_other MoE other head_sample draft_tail total')
for file in sorted(root.glob('loads44_00_*.npy')):
    step = file.stem.split('_')[-1]
    def stack(kind):
        return np.stack([np.load(root/f'{kind}44_{rank:02d}_{step}.npy')
                         for rank in range(16)], axis=1)
    x = stack('loads')
    t = stack('stages')
    full = (x[:, :, 1:78].sum(axis=(1, 3)) == 384 * 8).all(axis=1)
    if not full.any():
        continue
    t = t[full]
    layers = t[:, :, 1:78]
    def span(a, b):
        delta = layers[..., b] - layers[..., a]
        assert (delta >= 0).all()
        return delta.sum(-1)
    target = t[:, :, 77, 15] - t[:, :, 0, 0]
    index, mla, attn, moe = span(2, 3), span(4, 5), span(1, 7), span(8, 14)
    assert (attn >= index + mla).all()
    total = t[:, :, 78, 0] - t[:, :, 0, 0]
    head = t[:, :, 78, 1] - t[:, :, 77, 15]
    series = np.stack([target, index, mla, attn-index-mla, moe, target-attn-moe,
                       head, total-target-head, total], axis=-1) / 25000
    valid = ((series >= 0).all(axis=(1, 2)) & (series[..., -1] < 500).all(axis=1))
    if valid.any():
        print(step, valid.sum(), *(f'{v:.3f}' for v in np.median(series[valid].mean(1), axis=0)))

        # Medians across full steps. All intervals use the same rank's clock.
        sub = np.stack([span(a,b) for a,b in ((8,9),(9,10),(10,11),(11,12),(12,14))],axis=-1)
        print("  dispatch+other up activation down combine+other",
              np.round(np.median(sub[valid].mean(1),axis=0)/25000,3))
        draft = t[valid,:,78,1:15]
        intervals = np.diff(draft.astype(np.int64),axis=2)
        if (intervals>=0).all():
            print("  prepare embed DFly (correct sample)x5",
                  np.round(np.median(intervals.mean(1),axis=0)/25000,3))
