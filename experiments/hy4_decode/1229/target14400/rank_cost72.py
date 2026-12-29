"""Fit the timing variation of W4A8 expert work across ranks."""
from pathlib import Path
import numpy as np
from place72 import read, original

root = Path('logs/profile72')

def data(step):
    t = np.stack([np.load(root/f'stages44_{i:02d}_{step:05d}.npy')[:,1:78]
                  for i in range(16)],axis=2)
    x = np.stack([np.load(root/f'loads44_{i:02d}_{step:05d}.npy')[:,1:78]
                  for i in range(16)],axis=2)
    full = (x.sum(axis=(2,3)) == 576*8).all(axis=1)
    x,t = x[full], t[full].astype(np.int64)
    assert np.array_equal(np.take_along_axis(read(root,576,step),original[None],axis=2),
                          x.reshape(len(x),77,256))
    f = np.stack([((x+n-1)//n).sum(-1) for n in (1,16,32,64,128)],axis=-1)
    times = np.diff(t[...,8:13],axis=-1)/25.
    return f, times

def center(a):
    return a - a.mean(axis=2,keepdims=True)

def fit():
    train = [data(s) for s in (384,512)]
    f,t = [np.concatenate(rows) for rows in zip(*train)]
    x,y = center(f),center(t)
    # Remove rank bias before fitting the cost of one additional tile.
    x -= np.median(x,axis=(0,1))
    y -= np.median(y,axis=(0,1))
    coef = np.linalg.lstsq(x.reshape(-1,5),np.clip(y,-40,40).reshape(-1,4),rcond=None)[0]
    print('us per tile by stage',coef.round(3))
    bias = np.median(center(t)-center(f)@coef,axis=(0,1))
    print('us per rank',bias.sum(-1).round(1))
    return coef, bias

if __name__ == '__main__':
    coef, bias = fit()
    for s in (640,768,896,1024):
        f,t = data(s)
        a = center(t).sum(-1)
        pred = (center(f)@coef+bias).sum(-1)
        print(s,'correlation',round(np.corrcoef(pred.ravel(),a.clip(-60,60).ravel())[0,1],3),
              'mean peak us',a.max(-1).mean().round(2),pred.max(-1).mean().round(2))
