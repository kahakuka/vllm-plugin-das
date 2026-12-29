"""Test unchanged D576 arithmetic with alternative register and wave schedules."""
from statistics import median
from lease import check
import torch
import triton
from hcu_vllm_das.block_mla import fused
from mla_tile import _partial, _merge2


def run(heads, warps, tile, block, merge_warps, first):
    v = q.new_empty(rows * 32, 32, 512)
    m = q.new_empty((rows * 32, 32), dtype=torch.float32)
    l = torch.empty_like(m)
    y = q.new_empty(rows, 32, 512)
    om, ol = m.new_empty(rows, 32), m.new_empty(rows, 32)
    _partial[(rows * 32, 32 // heads)](q, kv, ids, v, m, l, scale, q.stride(0), q.stride(1),
                            kv.stride(0), ids.stride(0), kv.shape[0], 64, 64, True, heads, tile,
                            num_warps=warps, num_stages=1)
    _merge2[(32, rows, 512//block) if first else (rows, 32, 512//block)](v, m, l, sink, y, om, ol, 32, sink is not None,
                            block, first, tile, num_warps=merge_warps)
    return y, om, ol


def baseline():
    return fused(q, kv, ids, scale, sink, 64, 64, 2, True, None)


def equal(values):
    return all(torch.equal(a, b) for a, b in zip(values, ref))


def bench(fn):
    if not equal(fn()):
        return None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = fn()
    for _ in range(4):
        graph.replay()
    if not equal(outputs):
        return None
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = []
    for _ in range(5):
        a.record()
        for _ in range(25):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000 / 25)
    return round(median(samples), 2)


check()
torch.manual_seed(302)
rows = 48
scale = 192 ** -0.5
q = torch.randn(rows, 32, 576, device='cuda', dtype=torch.bfloat16)
kv = torch.randn(8*125000, 1, 576, device='cuda', dtype=torch.bfloat16)
sink = torch.randn(32, device='cuda')
options = [(32,2,t,b,m,f) for t in (32,8,2,1) for b,m,f in
           [(256,1,True),(256,1,False),(128,1,True),(512,2,True),(256,2,True)]]
options += [(16,w,t,256,1,True) for w in (1,2,4) for t in (32,1)]
ratios = {}
for pattern in ('independent','overlap'):
    ids = torch.randint(122112, (8, 6, 2048), device='cuda', dtype=torch.int32)
    if pattern == 'overlap':
        ids[:,1:,:1024] = ids[:,:1,:1024].clone()
    ids += torch.arange(8, device='cuda', dtype=torch.int32)[:,None,None] * 125000
    ids = ids.view(rows, 1, 2048)
    ref = baseline()
    base = bench(baseline)
    print(pattern, 'baseline', base)
    for option in options:
        check()
        if pattern=='overlap' and option not in ratios:
            continue
        try:
            time = bench(lambda: run(*option))
        except triton.runtime.errors.OutOfResources:
            time = None
        print(pattern, option, time if time else 'rejected')
        if time and time < base * 1.02:
            ratios.setdefault(option, []).append(time / base)
    print(pattern, 'recheck', bench(baseline))

for option, scores in ratios.items():
    if len(scores) < 2 or max(scores) >= .98:
        continue
    for use_sink in (True, False):
        if not use_sink:
            sink = None
        ids[0] = -1
        ids[1,0,100:] = len(kv)
        ref = baseline()
        if not equal(run(*option)):
            break
    else:
        print('candidate', option, scores)
    sink = torch.randn(32, device='cuda')
print('done')
