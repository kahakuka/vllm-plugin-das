"""Reassign physical slots without changing expert identities or routing."""
import json
from pathlib import Path
import sys
import numpy as np

sizes = (1, 16, 32, 64)
original = np.array(json.loads(Path('tiles.json').read_text()))


def read(step, measured):
    pattern = 'logs/loads44_' if measured else '../logs/eload'
    x = np.stack([np.load(f'{pattern}{i:02d}_{step:05d}.npy')[:, 1:78]
                  for i in range(16)], axis=2).reshape(128, 77, 256)
    if not measured:
        x = x[(x.sum(-1) == 512 * 8).all(axis=1)]
        assert len(x) >= 32
        return np.rint(x * (352 / 512)).astype(np.int32)
    x = x[(x.sum(-1) == 352 * 8).all(axis=1)]
    assert len(x) >= 32
    logical = np.take_along_axis(x, original.argsort(axis=1)[None], axis=2)
    assert np.array_equal(np.take_along_axis(logical, original[None], axis=2), x)
    return logical


def place(x, order):
    # Swap pairs to reduce rank-to-rank variance in rows and rounded tile counts.
    features = []
    for n, weight in zip(sizes, (.25, 1., .7, .25)):
        tiles = (x + n - 1) // n
        features.append(tiles * (weight ** .5 / tiles.mean()))
    return balance(np.concatenate(features), order)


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


if __name__ == '__main__':
    measured = sys.argv[1:] == ['measured']
    assert measured or sys.argv[1:] == ['estimate']
    train = read(512, measured)
    result = np.stack([place(train[:, layer], order) for layer, order in enumerate(original)])
    assert result.shape == (77, 256) and np.all(np.sort(result, axis=1) == np.arange(256))
    print('peak per layer for rows, 16, 32 and 64 tiles')
    for step in (512, 640, 768):
        x = train if step == 512 else read(step, measured)
        old, new = peak(x, original), peak(x, result)
        print(step, len(x), old.round(3), '->', new.round(3), 'percent', (100 * (new / old - 1)).round(2))
    file = Path('tiles44.json' if measured else 'tiles44_estimate.json')
    file.with_suffix('.tmp').write_text(json.dumps(result.tolist()))
    file.with_suffix('.tmp').replace(file)
