"""Reassign physical slots without changing expert identities or routing."""
import json
from pathlib import Path
import sys
import numpy as np

sizes = (1, 16, 32, 64)
original = np.array(json.loads(Path('tiles48.json').read_text()))


def balance(f, order):
    gram = f.T @ f
    d = gram.diagonal()
    distance = d[:, None] + d[None, :] - 2 * gram
    order = order.copy()
    owner = order.argsort() // 16
    sums = gram[order].reshape(16, 16, -1).sum(1)
    for _ in range(64):
        scores = sums[owner]
        scores = scores.diagonal()[:, None] - scores
        gain = scores + scores.T - distance
        a, b = np.unravel_index(gain.argmax(), gain.shape)
        if gain[a, b] <= 1e-6:
            break
        ra, rb = owner[a], owner[b]
        sums[ra] += gram[b] - gram[a]
        sums[rb] += gram[a] - gram[b]
        owner[a], owner[b] = rb, ra
    return np.argsort(owner, kind='stable')


def peak(x, order):
    y = np.take_along_axis(x, order[None], axis=2).reshape(-1, 16, 16)
    return np.array([((y + n - 1) // n).sum(-1).max(-1).mean() for n in sizes])


def read(root, total, step):
    x = np.stack([np.load(root / f'loads44_{i:02d}_{step:05d}.npy')[:, 1:78]
                  for i in range(16)], axis=2).reshape(128, 77, 256)
    x = x[(x.sum(-1) == total * 8).all(axis=1)]
    assert len(x) >= 32, (step, len(x))
    logical = np.take_along_axis(x, original.argsort(1)[None], axis=2)
    assert np.array_equal(np.take_along_axis(logical, original[None], axis=2), x)
    return logical


def optimize(x, order, weights):
    features = []
    for tile, weight in zip(sizes, weights):
        blocks = (x + tile - 1) // tile
        features.append(blocks * (weight ** .5 / blocks.mean()))
    return balance(np.concatenate(features), order)


if __name__ == '__main__':
    root, total = Path('logs/profile72'),576
    train = np.concatenate([read(root,total,s) for s in (384,512)])
    valid = read(root,total,640)
    test = read(root,total,768)
    avg = peak(valid,original)
    options = [original]
    for weights in [(0.25,1.,.7,.25),(1.,.5,.5,.1),(.1,1.,1.,1.)]:
        order = np.stack([optimize(train[:,i],o,weights) for i,o in enumerate(original)])
        assert order.shape == (77,256) and np.all(np.sort(order,axis=1)==np.arange(256))
        options.append(order)
    costs = np.stack([peak(valid,order)/avg for order in options])
    winner = costs.mean(1).argmin()
    order = options[winner]
    print('validation ratios (rows, tiles16, tiles32, tiles64)',costs.round(5), 'choice',winner)
    held = peak(test,order)/peak(test,original)
    print('held out',held.round(5),'mean',held.mean())
    if winner and held.mean()<.99 and held.max()<1.01:
        tmp = Path('tiles72.tmp')
        tmp.write_text(json.dumps(order.tolist()))
        tmp.replace('tiles72.json')
