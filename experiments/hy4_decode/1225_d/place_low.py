"""Compare static expert layouts on recorded steps. No inference or weight changes."""
from pathlib import Path
from place import assign, read
import numpy as np
import json

def small(step):
    x = read(step)
    return x[(x.sum(-1) == 128*8).all(axis=1)]

def peak(x, order, n):
    counts = np.take_along_axis(x, order[None], axis=2)
    tiles = ((counts+n-1)//n).reshape(len(x),77,16,16)
    return tiles.sum(-1).max(-1).mean()

# Per-step tile rounding charges inactive experts zero. Blend small and large batches.
def cost(x):
    return (((x+15)//16 + (x+31)//32) / 2).mean(axis=0)

train = 0.75*cost(small(128)) + 0.25*cost(read(512))
candidate = np.array(list(map(assign,train)))
assert candidate.shape == (77,256) and (np.sort(candidate)==np.arange(256)).all()
baseline = np.array(json.loads(Path('tiles.json').read_text()))
for step in (256,384,768,1024):
    x = small(step) if step < 512 else read(step)
    print('held out',step,'steps',len(x),'tokens',x[0,0].sum()//8)
    for n in (16,32):
        old,new = peak(x,baseline,n),peak(x,candidate,n)
        print(f'tile {n}: {old:.4f} -> {new:.4f} ({100*(new/old-1):+.2f}%)')
Path('tiles_low.json').write_text(json.dumps(candidate.tolist()))
