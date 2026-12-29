"""Balance the observed 32-row tile cliffs without changing logical routes."""
import numpy as np
from pathlib import Path
import json
from fit_wave72 import read,original
from place72 import balance

def cost(x,order):
    t=np.take_along_axis(x,order[None,:76],2).reshape(-1,76,16,16)
    n=((t+31)//32).sum(-1)
    load=t.sum(-1)
    peak=(15*((n+3)//4) + 2.7*n + .025*load).max(-1)
    return np.array([(n.max(-1)>20).sum(1).mean(),n.max(-1).mean(),load.max(-1).mean(),peak.sum(1).mean()/1000])

def solve(x,order,weight):
    tiles=(x+31)//32
    return balance(np.concatenate((tiles,x*weight)),order)

if __name__=='__main__':
    train=np.concatenate([read(s)[0] for s in (384,512)])
    valid=read(640)[0]
    plans=[original]
    for w in (0.,.008,.018,.032):
        plan=original.copy()
        for layer in range(76):
            plan[layer]=solve(train[:,layer],plan[layer],w)
        plans.append(plan)
    scores=np.stack([cost(valid,p) for p in plans])
    best=scores[:,-1].argmin()
    print('valid',scores.round(4),'best',best)
    assert best
    plan=plans[best]
    for step in (768,896):
        test=read(step)[0]
        before,after=cost(test,original),cost(test,plan)
        print(step,before.round(4),after.round(4))
        assert after[0]<before[0] and after[-1]<before[-1] and after[2]<1.02*before[2]
    assert (np.sort(plan,axis=1)==np.arange(256)).all()
    Path('wave72.json').write_text(json.dumps(plan.tolist())+'\n')
