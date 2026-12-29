from lease import check
check()
import torch
from statistics import median
from vllm.model_executor.layers.rotary_embedding.mrope import _mrope_apply
from strided_rotary import rotate

torch.manual_seed(6553)
def bench(g):
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(100):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*10

def reference(q,k,p,c,neox):
    x=q[:,:,192:].reshape(q.size(0),-1)
    _mrope_apply(p,x,k[:,2560:2624],c,64,64,12,10,10,True,neox)
    q[:,:,192:]=x.view(-1,32,64)

def candidate(q,k,p,c,neox):
    rotate(q[:,:,192:],k[:,2560:2624],p,c,neox,g)

def graph(fn):
    fn(*inputs)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(*inputs)
    return graph

dev='cuda'
cache=torch.randn(131072,64,device=dev).cos().bfloat16()
for neox in (False,True):
    for m in (48,54,60,66):
        check()
        q=torch.empty(m,32,256,device=dev,dtype=torch.bfloat16)
        k=torch.empty(m,10816,device=dev,dtype=q.dtype)
        p=torch.empty(3,m+7,device=dev,dtype=torch.long)[:,:m]
        inputs=(q,k,p,cache,neox)
        p.random_(0,131072)
        q.normal_()
        k.normal_()
        orig=graph(reference)
        for g in (2,4,8):
            opt=graph(candidate)
            for step in range(6):
                q.normal_()
                k.normal_()
                p.random_(0,131072)
                if step==0:
                    p[:]=torch.arange(122112,122112+m,device=dev)
                qr,kr=q.clone(),k.clone()
                reference(qr,kr,p,cache,neox)
                opt.replay()
                if not (q.equal(qr) and k.equal(kr)):
                    print('rejected',neox,m,g)
                    break
            else:
                baseline=[]
                trial=[]
                for i in range(7):
                    if i%2:
                        trial.append(bench(opt))
                        baseline.append(bench(orig))
                    else:
                        baseline.append(bench(orig))
                        trial.append(bench(opt))
                print('verified',neox,m,g,median(baseline),median(trial))
print('complete strided rotary')
