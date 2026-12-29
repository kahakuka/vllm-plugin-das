"""Show per-step GPU times and the per-worker range for full 96-way decode."""
from pathlib import Path
import numpy as np

paths=sorted(Path('logs/gaps72').glob('*.log'))
print('workers', len(paths))
samples=[]
for p in paths:
    rows=np.loadtxt(p,ndmin=2)
    assert rows.shape[1]==9 and np.all(np.isfinite(rows)) and np.min(rows)>=0, p
    batch=rows[(rows[:,0]==12)&(rows[:,1]==72),2:]
    if len(batch):
        samples.append(np.column_stack([batch,batch.sum(axis=1)]))
assert len(samples)==16, len(samples)
medians=np.stack([np.median(batch,axis=0) for batch in samples])
steps=np.concatenate(samples)
print('steady worker-steps',len(steps),'min per worker',min(map(len,samples)))
print('stage p50_ms p95_ms fastest_worker_p50 slowest_worker_p50')
for i,key in enumerate('prepare forward to_sample sample post_sample dfly to_next total'.split()):
    print(key,*np.round([*np.percentile(steps[:,i],[50,95]),medians[:,i].min(),medians[:,i].max()],4))
