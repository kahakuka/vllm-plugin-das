"""Check shared INT8 projections on changed inputs with rotating weights."""
from statistics import median
import torch
from lease import check
from shared_split72 import run as split
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm

def measure(m,n,k):
    a=torch.randint(-127,128,(m,k),dtype=torch.int8,device='cuda')
    w=torch.randint(-127,128,(8,n,k),dtype=torch.int8,device='cuda')
    s=torch.rand(m,1,device='cuda')*.02
    t=torch.rand(n,1,device='cuda')*.02
    def run(tile):
        if len(tile)==7:
            return [split(a,b,s,t,*tile) for b in w]
        return [triton_scaled_mm(a,b.t(),s,t,torch.bfloat16,None,*tile,use_heuristic=not tile) for b in w]
    graphs=[]
    best=(64,32,256) if n==4096 else (32,64,128)
    for tile in [(), best]+[(bm,bn,bk,warps,2,16,parts)
                           for parts in (2,4)
                           for bm,bn,warps in ((64,64,2),(64,64,4),(64,128,4),(32,64,2),(64,32,2))
                           for bk in (128,256)]:
        check()
        if run(tile)[0] is None:
            continue
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y=run(tile)
        if y[0] is not None:
            graphs.append((str(tile).replace(' ',''),g,y,[]))
    for repeat in range(10):
        a.random_(-127,128)
        s.uniform_(0,.02)
        t.uniform_(0,.02)
        if repeat==1:a.fill_(127)
        if repeat==2:s.zero_()
        for _,g,_,_ in graphs:g.replay()
        ref=graphs[0][2]
        for item in list(graphs):
            if not all(x.equal(y) for x,y in zip(ref,item[2])):
                print('excluded',m,n,k,item[0],repeat)
                graphs.remove(item)
    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for r in range(9):
        for _,g,_,times in graphs[r:]+graphs[:r]:
            g.replay()
            start.record()
            for _ in range(10):g.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end)*1000/80)
    print('exact',m,n,k,[(tile,round(median(times),3)) for tile,_,_,times in graphs])

check()
torch.manual_seed(123036)
for n,k in ((4096,6144),(6144,2048)):
    measure(36,n,k)
print('verified both shared splits 36')
