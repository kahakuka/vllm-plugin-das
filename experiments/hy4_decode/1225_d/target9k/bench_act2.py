from pathlib import Path
import os,sys,time
from lease import check
while not Path('runs/'+sys.argv[1]+'/done').exists():
    check()
    time.sleep(1)
os.environ['HIP_VISIBLE_DEVICES']='6'
import torch
from act_kernel import _quantize,_compact
torch.manual_seed(774)
x=torch.randn((16,512,4096),dtype=torch.bfloat16,device='cuda')*8
q=torch.empty((16,512,2048),dtype=torch.int8,device='cuda')
s=torch.empty((16,512),device='cuda')
def bench(f):
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(6):f()
    for _ in range(6):g.replay()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for i in range(50):g.replay()
    b.record();b.synchronize()
    return round(a.elapsed_time(b)*1000/300,2)
for i,data in enumerate([[232,18,33,0,1,1,0,2]+[4]*8,[8]*16,[42,11,7,1,0,1,25,1]*2,[0]*15+[256],[512]*4+[0]*12]):
    counts=torch.tensor(data,dtype=torch.int32,device='cuda')
    mask=torch.arange(512,device='cuda')[None,:]<counts[:,None]
    for w,n,h in [(4,32,0),(2,64,0),(1,128,0),(1,256,0)]+[(w,n,1) for w in [1,2,4] for n in (128,256,384,512)]:
        check()
        def run():
            kernel=_compact if h else _quantize
            return kernel[(n,) if h else (16,n)](x,q,s,counts,512,1,n,num_warps=w,enable_fp_fusion=False)
        q.zero_();s.zero_()
        mod=run()
        if n==32:ref=q.clone(),s.clone()
        if not q.equal(ref[0]) or not s.equal(ref[1]):
            print('FAIL',i,w,n,h, (s!=ref[1]).sum().item(),(q!=ref[0]).sum().item())
            continue
        print(i,w,n,h,bench(run),mod.n_regs,mod.n_spills)
