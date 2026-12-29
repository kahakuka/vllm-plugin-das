"""Validate 96 separately retained graph segments on changing inputs."""
from lease import check
check()
import torch
from vllm.logger import init_logger
init_logger("vllm.hy4.proj")
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm, _graph_counts

torch.manual_seed(122930)
import sys
m=int(sys.argv[1]) if len(sys.argv)>1 else 60
assert m in (54,60,66)
def tensors(n,k):
    return (torch.randint(-127,128,(m,k),dtype=torch.int8,device='cuda'),
            torch.randint(-127,128,(n,k),dtype=torch.int8,device='cuda'),
            torch.rand(m,1,device='cuda')*.02,torch.rand(n,1,device='cuda')*.02)

pairs=[tensors(10816,6144),tensors(6144,8192)]
def run():
    return tuple(try_scaled_mm(*x) for x in pairs)
assert all(x is not None for x in run())
graphs=[]
for i in range(96):
    if i%16==0: check()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outputs=run()
    assert all(x is not None for x in outputs),i
    graphs.append((g,outputs))
for j in range(6):
    for a,w,s,t in pairs:
        a.random_(-127,128)
        s.uniform_(0,.02)
        t.uniform_(0,.02)
        if j==1:a.zero_()
        if j==2:a.fill_(-127)
        if j==3:s.zero_()
    ref=run()
    for i,(g,outputs) in enumerate(graphs):
        g.replay()
        assert all(x.equal(y) for x,y in zip(outputs,ref)),(i,j)
print('verified graph reserve',_graph_counts)
