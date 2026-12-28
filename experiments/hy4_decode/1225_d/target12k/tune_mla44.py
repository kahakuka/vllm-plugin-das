"""Check all three sparse MLA outputs against qlm on actual TP2 shapes."""
from statistics import median
import time
import torch
import triton

from lease import check
from hcu_vllm_das.block_mla import fused
from layout44 import _partial, _merge2

check()
torch.manual_seed(2912)
start = time.monotonic()
rows = 44
scale = 192 ** -0.5


def rand(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device='cuda')


def run(group, width, first):
    v = q.new_empty(rows * 32, 32, 512)
    m = q.new_empty((rows * 32, 32), dtype=torch.float32)
    l = torch.empty_like(m)
    y = q.new_empty(rows, 32, 512)
    om, ol = m.new_empty(rows, 32), m.new_empty(rows, 32)
    _partial[(rows * 32,)](q, kv, ids, v, m, l, scale, q.stride(0), q.stride(1),
                            kv.stride(0), ids.stride(0), kv.shape[0], 64, 64, True,
                            group, num_warps=2, num_stages=1)
    grid = (32, rows, 512 // width) if first else (rows, 32, 512 // width)
    _merge2[grid](v, m, l, sink, y, om, ol, 32, sink is not None, width,
                  first, group, num_warps=1)
    return y, om, ol


def baseline():
    return fused(q, kv, ids, scale, sink, 64, 64, 2, True, None)


def match(values):
    return all(torch.equal(a, b) for a, b in zip(values, ref))


def bench(fn):
    assert match(fn())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = fn()
    for _ in range(5):
        graph.replay()
    assert match(outputs)
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(5):
        a.record()
        for _ in range(15):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000 / 15)
    return round(median(samples), 2)


q, kv = rand(rows, 32, 576), rand(122112, 1, 576)
sink = torch.randn(32, device='cuda')
ids = torch.randint(len(kv), (rows, 1, 2048), dtype=torch.int32, device='cuda')
ref = baseline()
print('baseline us', bench(baseline))
scores = []
for group in (1, 4, 16, 32, 2, 8):
    for width, first in ((256, True), (256, False), (128, True)):
        check()
        if time.monotonic() - start > 65:
            break
        params = group, width, first
        try:
            if not match(run(*params)):
                print('different', params)
                continue
            us = bench(lambda: run(*params))
            scores.append((us, params))
            print('layout', params, us, 'us identical')
        except triton.runtime.errors.OutOfResources:
            print('oversized', params)
check()
best = min(scores)[1]
print('recheck us', bench(baseline), best, bench(lambda: run(*best)), bench(baseline))
for sink in (sink, None):
    for pattern in ('invalid', 'clustered', 'random'):
        check()
        ids.random_(0, len(kv))
        if pattern == 'invalid':
            ids[0] = -1
            ids[1, :, 123:] = -1
            ids[2, :, 17:] = len(kv)
        elif pattern == 'clustered':
            ids.view(11, 4, 2048)[:, 1:] = ids[::4].clone()
        q.normal_()
        ref = baseline()
        assert match(run(*best))
        print('verified', best, 'sink', sink is not None, pattern)
print('passed layout', best)

