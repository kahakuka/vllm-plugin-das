"""Estimate a fixed one-to-one per-layer expert layout from the diagnostic counters."""
import json
import numpy as np

def read(step):
    return np.stack([np.load(f'logs/eload{rank:02d}_{step:05d}.npy')[:,1:78] for rank in range(16)],axis=2).reshape(128,77,256)
def assign(row):
    owners=[[] for _ in range(16)]
    load=np.zeros(16)
    for i in np.argsort(-row,kind='stable'):
        rank=min((i for i in range(16) if len(owners[i])<16),key=lambda k:load[k])
        owners[rank].append(int(i))
        load[rank]+=row[i]
    return sum(owners,[])
def report(test,order):
    x=np.take_along_axis(test,order[None,:,:],axis=2).reshape(128,77,16,16)
    load=x.sum(-1)
    print('imbalance',round(np.median(load.max(-1)/load.mean(-1)),3),
          'tiles 16/32/64', [round(np.ceil(x/n).sum(-1).max(-1).mean(),2) for n in [16,32,64]])
if __name__=='__main__':
    a=read(512).mean(axis=0)
    for name,cost in [('balance',a),('tiles',np.ceil(a/32)+a/64)]:
        order=np.array(list(map(assign,cost)))
        assert np.all(np.sort(order)==np.arange(256))
        inv=order.argsort(axis=1)
        assert np.array_equal(np.take_along_axis(order,inv,axis=1),np.tile(np.arange(256),(77,1)))
        with open(name+'.json','w') as f: json.dump(order.tolist(),f)
        print(name)
        for step in (768,1024):
            test=read(step)
            report(test,np.tile(np.arange(256),(77,1)))
            report(test,order)
