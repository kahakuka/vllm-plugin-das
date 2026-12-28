from pathlib import Path
import time,os,sys
from lease import check
while not Path('runs/'+sys.argv[1]+'/done').exists():
    check()
    time.sleep(1)
os.environ['HIP_VISIBLE_DEVICES']='3'
sys.path.insert(0,'row16')
import torch,triton
import triton.language as tl
from hcu_adapter.kernels import int8_scaled_mm_cpp as mm
@triton.jit
def _dot(A,W,SA,SW,Y,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,PARTS:tl.constexpr):
    i=tl.program_id(0)
    m=tl.arange(0,16)
    n=(i//PARTS)*BN+tl.arange(0,BN)
    k=i%PARTS*(K//PARTS)+tl.arange(0,BK)
    acc=tl.full((16,BN),0,tl.int32)
    for l in range(K//PARTS//BK):
        a=tl.load(A+m[:,None]*K+k[None,:]+l*BK)
        w=tl.load(W+n[:,None]*K+k[None,:]+l*BK)
        acc=tl.dot(a,tl.trans(w),acc)
    if PARTS==1:
        s=tl.load(SA+m)
        t=tl.load(SW+n)
        tl.store(Y+m[:,None]*N+n[None,:],acc.to(tl.float32)*s[:,None]*t[None,:])
    else:
        tl.store(Y+i%PARTS*N*16+m[:,None]*N+n[None,:],acc)
@triton.jit
def _sum(X,SA,SW,Y,N:tl.constexpr,PARTS:tl.constexpr):
    col=tl.program_id(0)*512+tl.arange(0,512)
    x=tl.load(X+tl.arange(0,PARTS)[:,None]*N*16+col[None,:])
    s=tl.load(SA+col//N)
    t=tl.load(SW+col%N)
    tl.store(Y+col,tl.sum(x,0).to(tl.float32)*s*t)
def bench(f):
    x=f()
    assert x is not None
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y=f()
    for _ in range(8): g.replay()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(120):g.replay()
    b.record(); b.synchronize()
    return round(a.elapsed_time(b)*1000/120,2),y.clone()
torch.manual_seed(133)
mm._library().plan_root=Path.cwd()/'ltplans'
for m in [32,16,8,24,28,4]:
  for n,k in [(4096,6144),(6144,2048),(4096,2048),(160,6144),(8192,6144),(6144,8192),(8192,2048),(2624,6144),(10816,6144),(10880,6144),(11264,6144),(12288,6144),(12288,2048),(2048,6144)]:
    check()
    a=torch.randint(-127,128,(m,k),device='cuda',dtype=torch.int8)
    w=torch.randint(-127,128,(n,k),device='cuda',dtype=torch.int8)
    sa=torch.rand((m,1),device='cuda')/100
    sw=torch.rand((n,1),device='cuda')/100
    base,ref=bench(lambda:mm.try_scaled_mm(a,w,sa,sw))
    mm.try_scaled_mm(a,w,sa,sw,tune=True)
    t,y=bench(lambda:mm.try_scaled_mm(a,w,sa,sw))
    print(m,n,k,base,t,ref.equal(y))
    if not ref.equal(y) or t>base:
        (Path('ltplans/gfx938_64')/f'{m}_{n}_{k}.plan').unlink(missing_ok=True)
