"""Verify the exact kernel dispatch at the checkpoint scale before serving."""
import torch
from hcu_vllm_das.block_mla import fused
from lease import check

check()
torch.manual_seed(306)
kv = torch.randn(12*125000, 1, 576, device='cuda', dtype=torch.bfloat16)
import sys
m=int(sys.argv[1])
assert m in (54,60,66)
for i in range(8):
    check()
    q = torch.randn(m, 32, 576, device='cuda', dtype=torch.bfloat16)
    ids = torch.randint(122112,(12,6,2048),device='cuda',dtype=torch.int32)
    if i & 2:
        ids[:,1:,:1024] = ids[:,:1,:1024].clone()
    ids += torch.arange(12,device='cuda',dtype=torch.int32)[:,None,None]*125000
    ids = ids[:m//6].view(m,1,2048)
    if i & 4:
        ids[0] = -1
        ids[1,0,100:] = kv.shape[0]
    sink = torch.randn(32,device='cuda') if i & 1 else None
    counts = torch.tensor([0,1,63,64,65,127,128,129,511,1024,2047,2048]*6,
                          device='cuda',dtype=torch.int64 if i&2 else torch.int32)[:m]
    def run(inline):
        if inline:
            return fused(q, kv, ids, 256**-.5, sink, 64, 128, 2, True, None, counts)
        col = torch.arange(2048, device='cuda', dtype=torch.int32)
        masked = ids.masked_fill(col >= counts.view(m,1,1), -1)
        return fused(q, kv, masked, 256**-.5, sink, 64, 64, 2, True, None)
    ref = run(False)
    assert all(a.equal(b) for a,b in zip(ref,run(True)))
    graphs = []
    for inline in (False, True):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = run(inline)
        graphs.append((g,out))
    for j in range(3):
        if j == 1:
            counts.random_(0,2049)
        if j == 2:
            counts.fill_(2048)
        ref = run(False)
        for g, out in graphs:
            g.replay()
            assert all(a.equal(b) for a,b in zip(ref,out))
    from statistics import median
    times = []
    for g, _ in graphs:
        samples = []
        a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(5):
            a.record()
            for _ in range(30):
                g.replay()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b)*1000/30)
        times.append(round(median(samples),3))
    print('exact', i, 'baseline/inline us', times)
print('verified mask',m)
