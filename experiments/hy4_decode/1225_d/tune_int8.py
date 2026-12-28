"""Offline hipBLASLt plan search for the projection shapes in HY4-Channel."""
import os, sys, time
from pathlib import Path
from lease import check
check()
import torch
from hcu_adapter.kernels import int8_scaled_mm_cpp as mm
torch.manual_seed(415)
mm._library().plan_root=Path.cwd()/'ltplans'
def elapsed(fn):
    for _ in range(4): fn()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(40): fn()
    b.record()
    b.synchronize()
    return round(a.elapsed_time(b)*25,2)

start=time.monotonic()
for m in map(int,sys.argv[1:] or (32,4,16,48,64,72,56,24,40,8,12,20,28,36,44,52,60,68)):
    for n,k in [(16384,6144),(6144,16384),(16384,2048),(2624,6144),(4096,6144),(6144,2048),
                (4096,2048),(160,6144),(12288,6144),(6144,6144),(2048,6144)]:
        check()
        if time.monotonic()-start>70:
            raise SystemExit("continue next startup")
        a=torch.randint(-127,128,(m,k),dtype=torch.int8,device='cuda')
        w=torch.randint(-127,128,(n,k),dtype=torch.int8,device='cuda')
        sa=torch.rand((m,1),device='cuda')/100
        sw=torch.rand((n,1),device='cuda')/100
        def run(tune=False): return mm.try_scaled_mm(a,w,sa,sw,tune=tune)
        x=run()
        if x is None: continue
        base=elapsed(run)
        y=run(True)
        opt=elapsed(run)
        torch.testing.assert_close(x,y,rtol=0.008,atol=1e-5)
        print(m,n,k,base,opt,round(base/opt,3),x.equal(y))
print('complete',round(time.monotonic()-start,1))
