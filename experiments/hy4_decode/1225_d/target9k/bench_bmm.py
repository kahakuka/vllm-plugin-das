from pathlib import Path
import sys,os,time
from lease import check
while not Path('runs/'+sys.argv[1]+'/done').exists():
    check()
    time.sleep(1)
os.environ['HIP_VISIBLE_DEVICES']='5'
import torch
torch.manual_seed(88)
def alloc(*shape):
    return torch.randn(*shape,dtype=torch.bfloat16,device='cuda')
def test(f):
    for _ in range(10):f()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(8):f()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(10):g.replay()
    a.record()
    for _ in range(40):g.replay()
    b.record()
    b.synchronize()
    return round(a.elapsed_time(b)*1000/320,2)
for rows in [32,16,8]:
    w=alloc(32,448,512)
    for name,x,wt in [('q',alloc(rows,32,256)[:,:,:192],w[:,:192]),('v',alloc(rows,32,512),w[:,192:].transpose(1,2))]:
        check()
        a=x.transpose(0,1)
        ref=torch.bmm(a,wt)
        for lay,b in enumerate([wt,wt.contiguous(),wt.transpose(1,2).contiguous().transpose(1,2)]):
            for outlay in [0,1]:
                y=alloc(rows,32,b.shape[-1]).transpose(0,1)
                if outlay:y=y.contiguous()
                t=test(lambda:torch.bmm(a,b,out=y))
                print(rows,name,lay,outlay,t,ref.equal(y),round(float((y.float()-ref.float()).norm()/ref.float().norm()),7))
