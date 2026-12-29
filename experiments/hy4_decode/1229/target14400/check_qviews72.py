"""Compare strided branches with independent inputs, including in-place rotation."""
from lease import check
check()
import sys
import torch
sys.path.insert(0,'twin72/hcu_vllm_das')
from index_rotate import run
from strided_rotary import rotate
from vllm.model_executor.layers.attention.qpack72 import pack

torch.manual_seed(7200)
def rand(*shape):
    return torch.randn(*shape,dtype=torch.bfloat16,device='cuda')
c=rand(131072,64)
w=rand(32,512,192).transpose(1,2)
def fused(q,b,k):
    rotate(q[:,:,192:],k,p,c,neox,4 if neox else 2)
    z=pack(q[:,:,:192].transpose(0,1),w,q[:,:,192:],64,128,4)
    assert z is not None
    return (q,k,b,z,*run(b,key,kw,p,c,2))
for i in range(8):
    neox=bool(i%2)
    p=torch.randint(0,131072,(3,72),device='cuda')
    key,kw=rand(72,128),rand(72,160)[:,128:]
    x=rand(72,12288)
    a,b=x.split((8192,4096),-1)
    q,b=a.view(72,32,256),b.view(72,32,128)
    k=rand(72,2624)[:,2560:].unsqueeze(1)
    ref=fused(q.contiguous(),b.contiguous(),k.clone())
    out=fused(q,b,k)
    for j,(u,v) in enumerate(zip(ref,out,strict=True)):
        assert u.dtype==v.dtype and u.shape==v.shape and u.view(torch.uint8).equal(v.view(torch.uint8)),(i,j)
print('verified 72 strided rotary, pack and index over 8 inputs')
