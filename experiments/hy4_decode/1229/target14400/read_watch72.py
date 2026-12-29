"""Report medians for complete full-load steps, subtracting only same-device timestamps."""
import numpy as np
from pathlib import Path
root=Path('logs/watch72')
for path in sorted(root.glob('loads44_00_*.npy')):
    suffix=path.name[-9:]
    def stack(key):
        return np.stack([np.load(root/f'{key}_{r:02d}_{suffix}')[:,1:78] for r in range(16)],1)
    loads=stack('loads44').sum(axis=(1,3))
    # The draft reuses the final layer's substage slots. Check the full
    # workload on all 77 layers and compare identical layers 1..76 only.
    a=stack('stages44')[:,:,:76]
    b=stack('detail')[:,:,:76]
    # The model reuses indices across four layers. A skipped indexer has
    # neither hook and no substage timestamps. Its measured duration is zero.
    skip=(a[...,2:4]==0).all(-1) & (b[...,3:7]==0).all(-1)
    a[...,2:4]=np.where(skip[...,None],a[...,4:5],a[...,2:4])
    b[...,3:7]=np.where(skip[...,None],a[...,4:5],b[...,3:7])
    times=np.stack([a[...,0],a[...,1],*np.moveaxis(b[...,:3],-1,0),a[...,2],
                    *np.moveaxis(b[...,3:7],-1,0),a[...,3],a[...,4],*np.moveaxis(b[...,7:10],-1,0),
                    a[...,5],a[...,6],a[...,7],a[...,8],*np.moveaxis(b[...,10:13],-1,0),
                    *np.moveaxis(a[...,9:13],-1,0),*np.moveaxis(b[...,13:16],-1,0),a[...,14],a[...,15]],-1)
    delta=np.diff(times,axis=-1)
    ok=(delta>=0).all(axis=(1,2,3)) & (times[...,0]>0).all(axis=(1,2))
    totals=delta.sum(axis=2)/25000
    ok&=(totals.sum(axis=-1)<500).all(axis=1)
    names='pre qkva norm qb rope index_q logits topk gather index_tail gap pack partial merge value gate out post route send shared_up recv up act down prepare_return send_back shared_down reduce finish'.split()
    for c in (80,88,96):
        keep=ok & (loads==c*6*8).all(axis=1)
        if keep.any():
            avg=np.median(totals[keep].mean(axis=1),axis=0)
            print(suffix,c,keep.sum(),dict(zip(names,map(float,avg.round(3)))))
