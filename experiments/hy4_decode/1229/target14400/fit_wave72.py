"""Measure masked MoE tile saturation under 96 real requests."""
from pathlib import Path
import json
import numpy as np

root=Path('logs/watch72')
original=np.array(json.loads(Path('tiles48.json').read_text()))
def read(step):
    def load(name):
        return np.stack([np.load(root/f'{name}_{i:02}_{step:05}.npy')[:,1:77] for i in range(16)],2)
    counts=load('loads44')
    a=load('stages44').astype('int64')
    keep=(counts.sum((2,3))==96*6*8).all(1)
    x,y=counts[keep],np.diff(a[keep,...,9:13],axis=-1)/25.
    logical=np.take_along_axis(x.reshape(-1,76,256),original[None,:76].argsort(-1),2)
    return logical,x,y

if __name__=='__main__':
    for step in (512,768):
        logical,x,y=read(step)
        print(step, x.shape, np.percentile(y,[5,50,95],axis=(0,1,2)).round(1))
        print('rank us',np.median(y.sum(-1),axis=(0,1)).round(1))
        for n in (16,32,64):
            tiles=((x+n-1)//n).sum(-1)
            print(n,[(int(t),int((tiles==t).sum()),*map(int,np.median(y[tiles==t],0)) ) for t in np.unique(tiles) if (tiles==t).sum()>500])
