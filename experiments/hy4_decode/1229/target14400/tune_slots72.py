"""Check the exact slot map on typical routes, duplicates and padding."""
from statistics import median
import torch
import triton
import triton.language as tl
from lease import check

@triton.jit
def _slots(Ids, Map, Out, N:tl.constexpr, B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(Ids+i,i<N,other=-1)
    x=tl.where(x<0,x+257,x)
    tl.store(Out+i,tl.load(Map+x),i<N)

def slots(ids,table,b):
    out=torch.empty_like(ids)
    _slots[(triton.cdiv(ids.numel(),b),)](ids,table,out,ids.numel(),b,num_warps=1)
    return out

def probe(m):
    check()
    table=torch.cat((torch.randperm(256,device='cuda'),torch.full((1,),-1,device='cuda')))
    ids=torch.empty(m,8,dtype=torch.long,device='cuda').random_(0,256)
    trials=[lambda: table[ids].to(ids.dtype)]
    for block in (64,128,256,512):
        trials.append(lambda b=block: slots(ids,table,b))
    graphs=[]
    for fn in trials:
        fn()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out=fn()
        graphs.append((g,out))
    samples=[[] for _ in graphs]
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(24):
        table[:256].copy_(torch.randperm(256,device='cuda'))
        ids.random_(-1,257)
        ids[0,:4]=torch.tensor([-1,256,0,255],device='cuda')
        ref=table[ids]
        for j in range(len(graphs)):
            k=(i+j)%len(graphs)
            g,out=graphs[k]
            g.replay()
            assert torch.equal(out,ref)
            a.record()
            for _ in range(200):
                g.replay()
            b.record()
            b.synchronize()
            samples[k].append(a.elapsed_time(b)*5)
    print('verified slots',m,[round(median(t),3) for t in samples],flush=True)

if __name__=='__main__':
    torch.manual_seed(7236)
    for m in (36,33,30):probe(m)
