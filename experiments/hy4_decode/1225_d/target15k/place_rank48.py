"""Minimize per-rank differences in predicted expert finish time."""
import json
from pathlib import Path
import numpy as np
from rank_cost48 import fit, read, root


def balance(cost, order, delay):
    # Rank cost is the sum of the assigned experts plus its dispatch delay.
    gram = cost.T @ cost
    diag = np.diag(gram)
    distance = diag[:,None] + diag[None,:] - 2*gram
    owner = order.argsort() // 16
    sums = gram[order].reshape(16,16,-1).sum(1) + np.outer(delay,cost.sum(0))
    for _ in range(64):
        score = sums[owner]
        score = np.diag(score)[:,None] - score
        gain = score + score.T - distance
        a,b = np.unravel_index(gain.argmax(),gain.shape)
        if gain[a,b] < 1.e-5:
            break
        i,j = owner[a],owner[b]
        sums[i] += gram[b] - gram[a]
        sums[j] += gram[a] - gram[b]
        owner[a],owner[b] = j,i
    return np.argsort(owner,kind='stable')


def cost(step):
    x = read(root,384,step)
    return sum(w*((x+n-1)//n) for n,w in zip((1,16,32,64,128),weights))


def evaluate(x, orders):
    def peak(order):
        t = np.take_along_axis(x,order[None],axis=2).reshape(-1,77,16,16).sum(-1)
        return (t+delay).max(-1).sum(1).mean()/1000
    a = np.array([peak(o) for o in orders])
    return (a-a[0]).round(4)


if __name__ == '__main__':
    coef, bias = fit()
    weights,delay = coef.sum(-1),bias.sum(-1)
    base = np.array(json.loads(Path('tiles48.json').read_text()))
    train = np.concatenate([cost(s) for s in (384,512)])
    orders = [base]
    for fraction in (0.,.5,1.,1.5):
        order = np.stack([balance(train[:,i],o,delay*fraction) for i,o in enumerate(base)])
        assert np.all(np.sort(order,axis=1)==np.arange(256))
        orders.append(order)
    scores = evaluate(cost(640),orders)
    print('validation delta ms',scores)
    best = scores.argmin()
    results = np.stack([evaluate(cost(s),orders) for s in (768,896,1024)])
    print('held out deltas ms',results,'winner',best)
    if best and results[:,best].max()<-.05:
        Path('rank48.tmp').write_text(json.dumps(orders[best].tolist()))
        Path('rank48.tmp').replace('rank48.json')
