import numpy as np
import sys
from pathlib import Path
labels=['layer','pre_ihc','index_prepare','index','query','mla','gate','o_proj','mid_ihc','dispatch','gemm1','activation','gemm2','unused','combine','post_ihc']
for path in sorted(Path('logs').glob((sys.argv[1] if len(sys.argv)>1 else 'ticks')+'_*.npy')):
    t=np.load(path).astype(float)/25000
    t=t[t[:,0,0].argsort()]
    mask=np.diff(t[:,0,0])
    ids=np.flatnonzero((mask>50)&(mask<500)&(t[:-1,78,0]>0))
    if not len(ids):
        print(path,'no full steps')
        continue
    d=t[ids,:78].copy()
    d[:,:,0]=np.concatenate([t[ids,0,0,None],d[:,:-1,15]],axis=1)
    for i in range(1,16):
        d[:,:,i]=np.where(d[:,:,i]>0,d[:,:,i],d[:,:,i-1])
    v=np.diff(d,axis=2).sum(axis=1)
    print(path,len(ids),'median step',round(np.median(mask[ids]),2),'target',round(np.median(v.sum(axis=1)),2),
          'after target',round(np.median(mask[ids]-v.sum(axis=1)),2))
    print(' '.join(f'{k}={m:.2f}' for k,m in zip(labels[1:],np.median(v,axis=0)) if m>0.01))
