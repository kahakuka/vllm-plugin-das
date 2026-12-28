import os,time
from pathlib import Path
os.environ['HIP_VISIBLE_DEVICES']='0'
while not Path('runs/base64/done').exists():
    if Path('STOP').exists():quit()
    time.sleep(1)
import torch
from row16.hcu_vllm_das.block_mla import fused as full
from tp2.hcu_vllm_das.block_mla import fused as shard
torch.manual_seed(100)
kwargs=dict(device='cuda',dtype=torch.bfloat16)
kv=torch.randn(122112,1,576,**kwargs)
scale=1/192**.5
for rows in [32,8,16]:
    q=torch.randn(rows,64,576,**kwargs)
    sink=torch.randn(64,device='cuda')
    ids=torch.randint(122112,(rows,1,2048),device='cuda',dtype=torch.int32)
    ids[0]=-1
    ids[1,:,128:]=-1
    ref=full(q,kv,ids,scale,sink,64,128,4,False,None)[0].float()
    for config in [(128,64,4,True),(64,128,4,False),(64,128,2,True),(128,128,4,False),(64,64,2,False),(128,64,2,True)]:
        def run(h):
            return shard(q[:,h:h+32].contiguous(),kv,ids,scale,sink[h:h+32],*config,None)[0]
        y=torch.cat([run(0),run(32)],dim=1).float()
        err=((y-ref).norm()/ref.norm()).item()
        assert err<.005 and y[0].abs().sum()==0,(rows,config,err)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out=run(0)
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for i in range(10):g.replay()
        a.record()
        for i in range(100):g.replay()
        b.record()
        b.synchronize()
        print(rows,config,'err',err,'us',a.elapsed_time(b)*10)
