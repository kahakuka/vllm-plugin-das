"""Build valid top-8 route samples with the measured per-expert counts for each layer."""
from pathlib import Path
import numpy as np
rng=np.random.default_rng(14400)
for m,root in [(24,Path('../../1225_d/target15k/logs/profile48')),(36,Path('logs/profile72'))]:
    loads=np.stack([np.load(root/f'loads44_{r:02d}_00512.npy')[:,1:78] for r in range(16)],axis=2)
    counts=loads[(loads.sum((2,3))==m*16*8).all(1)][0].reshape(77,256)
    result=[]
    for c in counts:
        assert c.max()<=m*16
        order=rng.permutation(256)
        x=np.repeat(order,c[order].astype(int)).reshape(8,m*16).T.copy()
        rng.shuffle(x)
        x=rng.permuted(x,axis=1)
        assert np.all(np.diff(np.sort(x),axis=1)>0) and np.array_equal(np.bincount(x.ravel(),minlength=256),c)
        result.append(x.reshape(16,m,8))
    np.save(f'route{m}.npy',np.array(result,dtype=np.int64))
    print(m,counts.shape,'verified 77 layers')
