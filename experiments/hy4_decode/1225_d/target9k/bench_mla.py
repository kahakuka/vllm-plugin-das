import os,time,sys,itertools
from pathlib import Path
from lease import check
while not Path('runs/'+sys.argv[1]+'/done').exists():
    check()
    time.sleep(1)
os.environ['HIP_VISIBLE_DEVICES']='0'
import torch,triton
from tp2rs.hcu_vllm_das.block_mla import fused,_partial
from tp2rs.hcu_vllm_das.split_mla import _merge
torch.manual_seed(171)
kwargs=dict(device='cuda',dtype=torch.bfloat16)
kv=torch.randn(122112,1,576,**kwargs)
rows=32
q=torch.randn(rows,32,576,**kwargs)
s=1/192**.5
sink=torch.randn(32,device='cuda')
ids=torch.randint(122112,(rows,1,2048),device='cuda',dtype=torch.int32)
ids[0]=-1
ids[1,:,128:]=-1
ref=fused(q,kv,ids,s,sink,64,128,2,True,None)[0].float()
def bench(f):
    f()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(3):f()
    for _ in range(5):g.replay()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(35):g.replay()
    b.record();b.synchronize()
    return round(a.elapsed_time(b)*1000/105,2)
for n in [64,128,32]:
    check()
    parts=2048//n
    v=q.new_empty(rows*parts,32,512)
    m=q.new_empty((rows*parts,32),dtype=torch.float32)
    l=torch.empty_like(m)
    out=q.new_empty(rows,32,512)
    om,ol=m.new_empty(rows,32),l.new_empty(rows,32)
    def merge(w):
        return _merge[(rows,32)](v,m,l,sink,out,om,ol,parts,True,num_warps=w)
    def run():
        return _partial[(rows*parts,)](q,kv,ids,v,m,l,s,q.stride(0),q.stride(1),kv.stride(0),ids.stride(0),kv.shape[0],n,d,reuse,num_warps=w,num_stages=1,matrix_instr_nonkdim=inst)
    for d,w,reuse,inst in itertools.product([128,64,256],[2,4,1,8],[True,False],[0,16]):
        if w==1 and n>=64 and reuse or n==128 and w<=2 and d>64 or n==32 and w==8:continue
        try:
            mod=run()
            merge(2)
            err=((out.float()-ref).norm()/ref.norm()).item()
            assert err<.005 and out[0].abs().sum()==0
            print('partial',n,d,w,reuse,inst,bench(run),round(err,6),mod.n_regs,mod.n_spills)
        except triton.runtime.errors.OutOfResources:
            pass
    for w in [2,1,4,8]:
        try:
            print('merge',n,w,bench(lambda:merge(w)))
        except triton.runtime.errors.OutOfResources:pass
