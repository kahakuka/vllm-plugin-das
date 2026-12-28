"""Fit measured MoE time per rank and evaluate placement on unused samples."""
import json
from pathlib import Path
import numpy as np
from place44 import original, sizes, read, balance


def weights(ref=False):
    row_count = 512 if ref else 352
    prefix = ('../logs/eload', '../logs/skew') if ref else ('logs/loads44_', 'logs/stages44_')
    def stack(name):
        return np.stack([np.load(f'{name}{r:02d}_00512.npy')[:, 1:78]
                         for r in range(16)], axis=2)
    x, t = map(stack, prefix)
    y = (t[..., 12] - t[..., 9]) / 25.0  # us
    good = (x.sum(axis=(2, 3)) == row_count * 8).all(axis=1)
    good &= (y > 0).all(axis=(1, 2))
    assert good.sum() >= 32
    x, y = x[good], y[good]
    def center(a):
        return (a - a.mean(2, keepdims=True)).ravel()
    target = center(y)
    z = np.stack([center(((x + n - 1) // n).sum(-1)) for n in sizes], axis=1)
    gram, rhs = z.T @ z, z.T @ target
    # Enumerate the active sets of this four-variable nonnegative fit.
    best, coeff = 0., np.zeros(len(sizes))
    for mask in range(1, 1 << len(sizes)):
        take = [i for i in range(len(sizes)) if mask >> i & 1]
        w = np.zeros(len(sizes))
        w[take] = np.linalg.lstsq(gram[np.ix_(take, take)], rhs[take], rcond=None)[0]
        gain = w @ rhs
        if w.min() >= 0 and gain > best:
            best, coeff = gain, w
    print('fit samples', len(x), 'rank-centered R2', round(best / (target @ target), 4))
    print('us per unit', dict(zip(sizes, coeff.round(5).tolist())))
    return coeff


def cost(x, w):
    return sum(c * ((x + n - 1) // n) for n, c in zip(sizes, w) if c > 0)


def predict(f, order):
    y = np.take_along_axis(f, order[None], axis=2).reshape(-1, 77, 16, 16).sum(-1)
    return (y.max(-1) - y.mean(-1)).sum(1) / 1000.


if __name__ == '__main__':
    w = weights()
    base = np.array(json.loads(Path('tiles44.json').read_text()))
    train = cost(read(512, True), w)
    result = np.stack([balance(train[:, i], order) for i, order in enumerate(base)])
    assert result.shape == (77, 256) and np.all(np.sort(result, axis=1) == np.arange(256))
    print('model only, sum of rank peak minus rank mean (ms) for tiles, tiles44, cost44')
    improve = []
    for step in (512, 640, 768):
        data = train if step == 512 else cost(read(step, True), w)
        vals = [predict(data, m) for m in (original, base, result)]
        means = np.mean(vals, axis=1)
        print(step, len(data), means.round(4), 'win rate vs tiles44', round(np.mean(vals[2] < vals[1]), 3))
        if step != 512:
            improve.append(min(means[:2]) - means[2])
    if min(improve) > 0.05:
        dest = Path('cost44.json')
        dest.with_suffix('.tmp').write_text(json.dumps(result.tolist()))
        dest.with_suffix('.tmp').replace(dest)
        print('wrote', dest)

