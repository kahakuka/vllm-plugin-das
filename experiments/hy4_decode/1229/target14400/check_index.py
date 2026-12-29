from lease import check
check()
from statistics import median
import torch
from vllm.model_executor.layers.rotary_embedding.mrope import _mrope_apply
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
from index_rotate import run


def native():
    qp=q[:,:,64:].reshape(m,-1)
    # Use an independent K for the in-place native kernel.
    kp=k0[:,64:]
    _mrope_apply(p,qp,kp,c,64,64,12,10,10,True,False)
    keys=torch.cat((k[:,:64],kp),-1)
    query=torch.cat((q[:,:,:64],qp.view(m,32,64)),-1)
    y,s=per_token_group_quant_fp8(query.view(-1,128),128,column_major_scales=False,use_ue8m0=True)
    return y.view_as(q),keys,w*s.view(m,32)*128**-.5*32**-.5


def graph(fn):
    fn()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out=fn()
    return graph,out


def measure(graph):
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(100):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*10


torch.manual_seed(332)
def rand(*shape):
    return torch.randn(*shape,dtype=torch.bfloat16,device='cuda')
c=rand(135168,64).cos()
for m in (60,54,66,48):
    q=rand(m,32,128)
    k=rand(m,128)
    k0=k.clone()
    w=rand(m,160)[:,128:]
    p=torch.empty(3,m+11,dtype=torch.long,device='cuda')[:,:m].random_(0,135168)
    base,ref=graph(native)
    for group in (1,2,4,8):
        check()
        trial,out=graph(lambda:run(q,k,w,p,c,group))
        for i in range(12):
            q.normal_()
            k.normal_()
            k0.copy_(k)
            w.normal_()
            p.random_(0,135168)
            if i==0:p[:]=torch.arange(122112,122112+m,device='cuda')
            if i==1:q.zero_()
            if i==2:q.fill_(1.)
            if i==3:q.mul_(.00001)
            if i==4:q.mul_(64.)
            if i==5:q.mul_(1.e-12)
            if i==6:q.mul_(1.e-9)
            base.replay()
            trial.replay()
            diff=[(x.view(torch.uint8)!=y.view(torch.uint8)).sum().item() for x,y in zip(ref,out)]
            if any(diff):
                print('mismatch',m,group,i,diff)
                break
        else:
            times=[[],[]]
            for i in range(9):
                for j in (i%2,1-i%2):
                    times[j].append(measure((base,trial)[j]))
            print('verified',m,group,*map(median,times))
print('complete index rotation')
