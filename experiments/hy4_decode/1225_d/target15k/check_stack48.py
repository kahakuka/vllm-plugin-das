"""Verify the exact kernel dispatch at the checkpoint scale before serving."""
import torch
from hcu_vllm_das.block_mla import fused
from lease import check

check()
torch.manual_seed(306)
kv = torch.randn(8*125000, 1, 576, device='cuda', dtype=torch.bfloat16)
for i in range(8):
    check()
    q = torch.randn(48, 32, 576, device='cuda', dtype=torch.bfloat16)
    ids = torch.randint(122112,(8,6,2048),device='cuda',dtype=torch.int32)
    if i & 2:
        ids[:,1:,:1024] = ids[:,:1,:1024].clone()
    ids += torch.arange(8,device='cuda',dtype=torch.int32)[:,None,None]*125000
    ids = ids.view(48,1,2048)
    if i & 4:
        ids[0] = -1
        ids[1,0,100:] = kv.shape[0]
    sink = torch.randn(32,device='cuda') if i & 1 else None
    def run(width):
        return fused(q, kv, ids, 256**-.5, sink, 64, width, 2, True, None)
    ref = run(64)
    assert all(a.equal(b) for a,b in zip(ref,run(128)))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(128)
    for _ in range(3):
        graph.replay()
        assert all(a.equal(b) for a,b in zip(ref,out))
    print('exact', i)
print('verified stack48')
