import os
from lease import check
os.environ['HIP_VISIBLE_DEVICES']='5'
check()
import torch
from fused_gate import gate
torch.manual_seed(3158)
def bench(f):
    f()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(10):out=f()
    for i in range(12):graph.replay()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for i in range(100):graph.replay()
    b.record();b.synchronize()
    return a.elapsed_time(b)
for rows in [32,16,8]:
    for stride in [10816,8192]:
        check()
        x=torch.randn(rows,8192,dtype=torch.bfloat16,device='cuda')
        g=(torch.randn(rows,stride,dtype=torch.bfloat16,device='cuda')*7)[:,-8192:]
        native=lambda:x*torch.sigmoid(g)
        fused=lambda:gate(x,g)
        y,z=native(),fused()
        print(rows,stride,bench(native),bench(fused),(y!=z).sum().item(),float((y.float()-z.float()).norm()/y.float().norm()))
