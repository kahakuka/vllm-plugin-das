"""Compare the production schedule against all checkpoint-supported gfx938 modes."""
import numpy as np
from tune_hipc72 import sample,tune,check
import torch

def inputs(a,b):
    return list(torch.tensor(np.concatenate([sample(a,72)[16:],sample(b,72)[16:]])))

if __name__=='__main__':
    check()
    torch.manual_seed(1372)
    torch.set_default_device('cuda')
    train=inputs(384,512)
    test=inputs(640,768)
    prod=dict(MODE=1322,PERSISTENT_MULTIPLIER=6)
    for n,k in [(4096,6144),(6144,2048)]:
        best=tune(n,k,32,train,test,72,True,current=prod)
        print('verified extra',n,best,flush=True)
