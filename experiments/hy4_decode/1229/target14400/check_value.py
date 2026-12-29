"""Validate actual V projection wrapper on supported shapes and untouched fallback."""
from pathlib import Path
import importlib.util
import torch
from lease import check

check()
p=Path('vproj72/vllm/model_executor/layers/attention/value72.py')
spec=importlib.util.spec_from_file_location('check_projection',p)
v=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
torch.manual_seed(12295)
for m in (48,54,60,66,72):
    check()
    x=torch.randn(m,32,512,dtype=torch.bfloat16,device='cuda').transpose(0,1)
    w=torch.randn(32,512,256,dtype=x.dtype,device=x.device)
    y=torch.empty(m,32,256,dtype=x.dtype,device=x.device)
    out=torch.empty_like(y)
    if m==48:
        y.fill_(3)
        assert not v.try_project(x,w,y) and y.eq(3).all()
        print('fallback',m)
        continue
    assert v.try_project(x,w,y)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        assert v.try_project(x,w,y)
    for i in range(12):
        w.normal_()
        x.normal_()
        x[0,i]=0
        torch.bmm(x,w,out=out.transpose(0,1))
        y.fill_(float('nan'))
        g.replay()
        assert torch.equal(y,out)
    print('exact',m)
print('verified vproj72')
