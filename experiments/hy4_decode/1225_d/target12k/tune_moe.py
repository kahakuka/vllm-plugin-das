"""Measure HIPC schedules at EP16 with the HY4 long-decode routing skew."""
import json
from pathlib import Path
import numpy as np
from lease import check


def profiles():
    trace = np.stack([np.load(f'../logs/eload{i:02d}_00512.npy')[:, 1:78]
                      for i in range(16)], axis=2).reshape(128, 77, 256)
    assert np.all(trace.sum(-1) == 512 * 8)
    order = np.array(json.loads(Path('tiles.json').read_text()))
    x = np.take_along_axis(trace, order[None], axis=2).reshape(-1, 16, 16)
    x = np.rint(x * (352 / 512)).astype('int32')
    indices = np.random.default_rng(1229).choice(len(x), 24, replace=False)
    cases = []
    for i, idx in enumerate(indices):
        rows = x[idx]
        cost = np.ceil(rows / (1, 16, 32)[i % 3]).sum(-1)
        cases.append(rows[cost.argmax()])
    return np.stack(cases)


def bench(n, k, counts):
    import torch
    from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc as gemm
    from deepgemm.configs.w4a8_masked_hipc import select_w4a8_hipc_masked_config as config
    e, m = 16, 704
    a = (torch.randint(-127, 128, (e, m, k), dtype=torch.int8), torch.rand(e, m, 1) / 100)
    b = (torch.randint(-127, 128, (e, n, k // 2), dtype=torch.int8), torch.rand(e, n, 1) / 100)
    out = torch.empty(e, m, n, dtype=torch.bfloat16)
    masks = [torch.arange(m)[None, :] < c[:, None] for c in counts]
    params, refs, times = [], [], {}
    stream = torch.cuda.Stream()
    for hint in [16, 32, 8, 14, 4, 56, 84, 128]:
        check()
        cfg = config(hint, n, k, e)
        if cfg in params:
            continue
        params.append(cfg)
        for j, c in enumerate(counts):
            out.fill_(float('nan'))
            gemm(a, b, out, c, hint)
            valid = out[masks[j]]
            if hint == 16:
                assert torch.isfinite(valid).all()
                refs.append(valid)
            elif not torch.equal(refs[j], valid):
                print('rejected', n, hint, cfg, j)
                break
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for c in counts:
                    gemm(a, b, out, c, hint)
            timings = []
            u, v = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            graph.replay()
            for _ in range(5):
                u.record()
                for _ in range(6):
                    graph.replay()
                v.record()
                v.synchronize()
                timings.append(u.elapsed_time(v) * 1000 / (6 * len(counts)))
            times[hint] = float(np.median(timings))
            print(n, hint, cfg, 'us', round(times[hint], 3), 'all live rows identical')
    best = min(times, key=times.get)
    return best if times[best] < times[16] * .98 else 16


if __name__ == '__main__':
    check()
    import torch
    torch.manual_seed(1229)
    torch.set_default_device('cuda')
    counts = list(torch.tensor(json.loads(Path('moe_counts.json').read_text()), dtype=torch.int32))
    selected = [bench(n, k, counts) for n, k in [(4096, 6144), (6144, 2048)]]
    print('selected', selected)
    Path('moe_hints.json').write_text(json.dumps(selected))
