from lease import check
check()
import torch
from flash_mla import flash_mla_sparse_fwd
D=torch.bfloat16; rows=48; q=torch.randn(rows,64,576,dtype=D,device='cuda'); kv=torch.randn(122112,1,576,dtype=D,device='cuda'); ids=torch.randint(kv.shape[0],(rows,1,2048),device='cuda',dtype=torch.int32); sink=torch.full((64,),10.,device='cuda'); scale=1/192**.5
for _ in range(10): flash_mla_sparse_fwd(q,kv,ids,scale,512,attn_sink=sink)
a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record()
for _ in range(100):flash_mla_sparse_fwd(q,kv,ids,scale,512,attn_sink=sink)
b.record();b.synchronize();print(a.elapsed_time(b)*10)
