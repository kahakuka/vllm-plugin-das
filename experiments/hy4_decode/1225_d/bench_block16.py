from lease import check
check()
import torch
from flash_mla import flash_mla_sparse_fwd
from mapped.hcu_vllm_das.block_mla import fused
D=torch.bfloat16; rows=16
q=torch.randn(rows,64,576,dtype=D,device='cuda'); kv=torch.randn(122112,1,576,dtype=D,device='cuda'); ids=torch.randint(kv.shape[0],(rows,1,2048),device='cuda',dtype=torch.int32); sink=torch.full((64,),10.,device='cuda'); scale=1/192**.5

def bench(fn):
 for _ in range(20): fn()
 torch.cuda.synchronize(); a,b=torch.cuda.Event(True),torch.cuda.Event(True); a.record()
 for _ in range(100): fn()
 b.record(); b.synchronize(); return a.elapsed_time(b)*10
print('native',bench(lambda:flash_mla_sparse_fwd(q,kv,ids,scale,512,attn_sink=sink)))
for n,d,w,reuse in [(64,128,4,False),(64,128,8,False),(128,64,4,True),(128,64,8,True),(256,32,4,True),(256,32,8,True)]:
 def f(n=n,d=d,w=w,reuse=reuse): return fused(q,kv,ids,scale,sink,n,d,w,reuse,None)
 print('block',n,d,w,reuse,bench(f))
