"""Check the 54-row capacity on observed low and high expert loads."""
from tune_hipc72 import sample, tune, check
import torch
import json
from pathlib import Path
import numpy as np

check()
torch.manual_seed(2954)
torch.set_default_device('cuda')
def data(s1,s2):
    return list(torch.tensor(np.concatenate([sample(s,m)[:8] for s in (s1,s2) for m in (48,72)])))
train,test=data(384,512),data(640,768)
plans=[tune(n,k,16,train,test,54) for n,k in ((4096,6144),(6144,2048))]
print('validated',plans)
p=Path('hipc54.tmp')
p.write_text(json.dumps(plans))
p.replace('hipc54.json')
