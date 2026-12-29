"""Retune masked GEMM on full-load rank histograms from the 80/88 client profile."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from lease import check
from tune_hipc72 import tune

def sample(width):
    root=Path('logs/watch72' if width==72 else 'logs/detail66')
    batches=[]
    for f in sorted(root.glob('loads44_00_*.npy')):
        x=np.stack([np.load(root/f'loads44_{i:02d}_{f.name[-9:]}')[:,1:78] for i in range(16)],axis=2)
        full=(x.sum(axis=(2,3))==width*8*8).all(axis=1)
        batches.append(x[full])
    data=np.concatenate(batches)
    print('full steps',len(data))
    assert len(data)>=8
    rng=np.random.default_rng(2966)
    for block in np.array_split(data,2):
        rows=block.reshape(-1,16,16)
        cases=[]
        for i,j in enumerate(rng.choice(len(rows),48,replace=False)):
            x=rows[j]
            size=(1,16,32,64)[i%4]
            cases.append(x[((x+size-1)//size).sum(1).argmax()])
        yield list(torch.tensor(np.stack(cases).astype(np.int32)))

if __name__=='__main__':
    check()
    width=int(sys.argv[1])
    assert width in (60,66,72)
    torch.manual_seed(2930)
    torch.set_default_device('cuda')
    train,test=sample(width)
    prev=json.loads(Path(f'hipc{width}.json').read_text())
    plans=[tune(n,k,32 if width==72 else 16,train,test,width,extended=True,current=cfg)
           for (n,k),cfg in zip(((4096,6144),(6144,2048)),prev)]
    print('validated',plans)
    p=Path(f'live{width}.tmp')
    p.write_text(json.dumps(plans))
    p.replace(f'live{width}.json')
