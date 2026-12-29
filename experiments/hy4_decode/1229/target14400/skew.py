"""Within-rank clock differences for full-batch decode stages and rank skew."""
from pathlib import Path
import numpy as np

for n,root in [(48,Path('../../1225_d/target15k/logs/profile48')),(72,Path('logs/profile72'))]:
    stacks=[]
    for f in sorted(root.glob('loads44_00_*.npy')):
        step=f.stem.split('_')[-1]
        def stack(kind):
            return np.stack([np.load(root/f'{kind}44_{r:02d}_{step}.npy') for r in range(16)],axis=1)
        full=(stack('loads')[:,:,1:78].sum(axis=(1,3)) == n*64).all(1)
        if full.any():
            stacks.append(stack('stages')[full])
    a=np.concatenate(stacks)
    stage=a[:,:,1:78].astype(float)
    groups={'ihc+gather':[(0,1)],'index':[(2,3)],'q+kv':[(1,4),(3,2)],
            'mla':[(4,5)],'gate+o':[(5,7)],'RS+ihc':[(7,8)],'dispatch':[(8,9)],
            'up':[(9,10)],'act':[(10,11)],'down':[(11,12)],'combine':[(12,14)]}
    print(n,'per step ms')
    for name,pairs in groups.items():
        dt=sum(stage[...,j]-stage[...,i] for i,j in pairs)
        dt=dt[(dt>=0).all((1,2))]
        assert len(dt)>0.95*len(stage)
        t=np.median(dt.sum(2)/25000,0)
        print(name,round(t.min(),3),round(t.mean(),3),round(t.max(),3),t.argmax())
    draft=np.median(np.diff(a[:,:,78,1:15].astype(float),axis=-1)/25000,axis=(0,1))
    print('draft',np.round(draft,3))
