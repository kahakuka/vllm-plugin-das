"""Keep all six graph groups live through every replay, changing data in place."""
from lease import check
check()
import torch
from vllm.logger import init_logger
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm, _graph_counts
init_logger("vllm.hy4.proj")
torch.manual_seed(1230640)
def tensors(m,n,k):
    return (torch.randint(-127,128,(m,k),dtype=torch.int8,device='cuda'),
            torch.randint(-127,128,(n,k),dtype=torch.int8,device='cuda'),
            torch.rand(m,1,device='cuda')*.02,torch.rand(n,1,device='cuda')*.02)
def run(pairs):
    return tuple(try_scaled_mm(*x) for x in pairs)
import sys
focus=int(sys.argv[1]) if len(sys.argv)>1 else None
assert focus in (None,60,66,72)
sizes=(focus,focus) if focus else (66,60,54,66,60,54)
banks=[]
for m in sizes:
    check()
    pairs=[tensors(m,10816,6144),tensors(m,6144,8192)]
    assert all(x is not None for x in run(pairs))
    graphs=[]
    for i in range(80):
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outputs=run(pairs)
        assert all(x is not None for x in outputs),(len(banks),i)
        graphs.append((g,outputs))
    banks.append((pairs,graphs))
for j in range(5):
    for pairs,graphs in reversed(banks):
        check()
        for a,w,s,t in pairs:
            a.random_(-127,128)
            s.uniform_(0,.02)
            t.uniform_(0,.02)
            if j==1:a.zero_()
            if j==2:a.fill_(127)
            if j==3:t.zero_()
        ref=run(pairs)
        for i,(g,outputs) in enumerate(graphs):
            g.replay()
            assert all(x.equal(y) for x,y in zip(outputs,ref)),(i,j)
assert len(_graph_counts)==len(sizes) and all(k[1]==1 and v==160 for k,v in _graph_counts.items())
print('verified',len(banks)*80,'retained graph segments',_graph_counts)
