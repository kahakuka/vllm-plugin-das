"""Tune vendor HIPC persistent scheduling with observed TP2 rank loads."""
import json
import sys
from pathlib import Path
from statistics import median
import numpy as np
from lease import check


def sample(step, width):
    rows = np.stack([np.load(f"{'logs' if width==72 else '../../1225_d/target15k/logs'}/profile{width}/loads44_{i:02d}_{step:05d}.npy")[:, 1:78]
                     for i in range(16)], axis=2)
    rows = rows[(rows.sum(axis=(2, 3)) == width*8*8).all(1)].reshape(-1, 16, 16)
    rng = np.random.default_rng(step)
    cases = []
    for i, j in enumerate(rng.choice(len(rows), 32, replace=False)):
        x = rows[j]
        size = (1, 16, 32, 64)[i % 4]
        cases.append(x[((x+size-1)//size).sum(1).argmax()])
    return np.stack(cases).astype(np.int32)


def tune(n, k, hint, train, test, width, extended=False, current=None):
    import torch
    from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc as gemm
    from deepgemm.configs.w4a8_masked_hipc import select_w4a8_hipc_masked_config as config

    e, m = 16, width*16
    a = (torch.randint(-127, 128, (e, m, k), dtype=torch.int8), torch.rand(e, m, 1)/100)
    b = (torch.randint(-127, 128, (e, n, k//2), dtype=torch.int8), torch.rand(e, n, 1)/100)
    out = torch.empty(e, m, n, dtype=torch.bfloat16)
    base = config(hint, n, k, e)
    modes = {config(h, n, k, e)['MODE'] for h in [4, 8, 16, 32, 56, 128]}
    if extended:
        base = dict(MODE=1322, PERSISTENT_MULTIPLIER=8)
        modes.update([1070, 2282])
    configs = [current if current is not None else base]
    for mode in sorted(modes):
        for mult in ((4, 5, 6, 7, 8, 9, 10, 12, 16) if current is not None else (4, 6, 8, 10, 12, 16)):
            option = dict(MODE=mode, PERSISTENT_MULTIPLIER=mult)
            if option not in configs:
                configs.append(option)

    def bench(counts, choices):
        masks = [torch.arange(m)[None, :] < c[:, None] for c in counts]
        refs = []
        for c, mask in zip(counts, masks):
            out.fill_(float("nan"))
            gemm(a, b, out, c, hint)
            refs.append(out[mask])
            assert torch.isfinite(refs[-1]).all()
        times = {}
        for index in choices:
            check()
            cfg = configs[index]
            for c, mask, ref in zip(counts, masks, refs):
                out.fill_(float("nan"))
                gemm(a, b, out, c, hint, config=cfg)
                if not torch.equal(ref, out[mask]):
                    print('rejected', n, cfg)
                    break
            else:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for c in counts:
                        gemm(a, b, out, c, hint, config=cfg)
                graph.replay()
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                samples = []
                for _ in range(5):
                    start.record()
                    for _ in range(5):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end)*1000/(5*len(counts)))
                times[index] = median(samples)
                print(n, index, cfg, round(times[index], 3), 'us live rows identical')
        return times

    first = bench(train, range(len(configs)))
    print(n, 'held out')
    second = bench(test, [0] + sorted((i for i in first if i), key=first.get)[:3])
    ratio = {i:max(first[i]/first[0], second[i]/second[0]) for i in second}
    best = min(ratio, key=ratio.get)
    print(n, 'best', configs[best], 'worst ratio', ratio[best])
    return configs[best] if ratio[best] < .98 else None


if __name__ == '__main__':
    check()
    width = int(sys.argv[1]) if sys.argv[1:] else 72
    assert width in (48,72)
    import torch
    torch.manual_seed(1229)
    torch.set_default_device('cuda')
    def data(s1, s2):
        return list(torch.tensor(np.concatenate((sample(s1, width)[:16], sample(s2, width)[:16]))))
    train, test = data(384, 512), data(640, 768)
    extended = sys.argv[2:] == ['extended']
    assert not extended or width == 72
    choices = [tune(n, k, 16 if width==48 else h, train, test, 72, extended) for n, k, h in [(4096, 6144, 32), (6144, 2048, 32)]]
    print('validated', choices)
    output = Path('hipc48_more.json' if extended else f'hipc{width}.json' if width==72 else 'hipc48in72.json')
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(choices))
    tmp.replace(output)
