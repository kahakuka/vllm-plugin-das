from lease import check
import torch
from statistics import median
from draft_top import local_pair,top
check()
torch.manual_seed(1290)
def native(x,start):
    v,i=x.max(-1)
    return torch.stack([v.float(),(i+start).float()],-1)
def old_top(p):
    z=p.view(m,2,2)
    return z[:,:,1].gather(1,z[:,:,0].argmax(-1,keepdim=True)).squeeze(-1).long()
def bench(fn):
    for _ in range(4):fn()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        result=fn()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times=[]
    for _ in range(5):
        a.record()
        for _ in range(100):g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b)*10)
    return g,result,round(median(times),3)
for dtype in (torch.bfloat16,torch.float32):
    for m in (8,9,10,11,12):
        check()
        x=torch.randn(m,60416,dtype=dtype,device='cuda')
        y=torch.randn_like(x)
        p=torch.randn(m,4,device='cuda')
        _,_,base=bench(lambda:(native(x,60416),old_top(p)))
        results=[]
        for block in (1024,2048,4096):
            g,(pair,ids),t=bench(lambda:(local_pair(x,60416,block),top(p)))
            for j in range(14):
                x.normal_()
                y.normal_()
                x[0].fill_(-float('inf'))
                x[1,2::1024]=20
                x[2,60415]=float('inf')
                x[3,1022:1025]=float('nan')
                x[3,0]=float('inf')
                x[4].zero_()
                y[4].zero_()
                y[5,0]=float('nan')
                ref=native(x,60416)
                p.copy_(torch.cat([native(y,0),ref],-1))
                g.replay()
                torch.testing.assert_close(pair,ref,rtol=0,atol=0,equal_nan=True)
                assert ids.equal(old_top(p))
                torch.testing.assert_close(local_pair(y,0,block),native(y,0),rtol=0,atol=0,equal_nan=True)
            results.append(t)
        print('exact',dtype,m,base,results)
print('verified draft')
