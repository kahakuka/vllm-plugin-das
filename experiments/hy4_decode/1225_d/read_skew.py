from pathlib import Path
import numpy as np
for path in sorted(Path('logs').glob('eload00_*.npy')):
    step=path.name.split('_')[-1]
    if not all(Path(f'logs/eload{i:02}_{step}').exists() for i in range(16)):
        continue
    counts=np.stack([np.load(f'logs/eload{i:02}_{step}') for i in range(16)],axis=2)[:,1:78]
    total=counts.sum(axis=(2,3))
    size=int(np.median(total))
    if size==0:
        continue
    valid=total==size
    tok=counts[valid]
    def imbalance(x):
        return np.median(x.max(axis=1)/x.mean(axis=1))
    avg=counts.mean(axis=0).reshape(77,256)
    def group_cost(n):
        return np.mean((np.ceil(tok/n).sum(axis=-1)).max(axis=1))
    print(step,'rows',size/128,'valid',len(tok),'load imbalance',round(imbalance(tok.sum(axis=-1)),2),
          'expert_max',np.percentile(tok.max(axis=(1,2)),[10,50,90]),
          'tiles_16',round(group_cost(16),2),'tiles_32',round(group_cost(32),2),
          'top_5_share',round(np.sort(avg,axis=1)[:,-5:].sum()/avg.sum(),3))
