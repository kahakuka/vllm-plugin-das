"""Compare vendor masked W4A8 HIPC schedules on measured HY4 expert traffic."""
from lease import check
check()
import json, time
from pathlib import Path
import numpy as np
from place import read
import torch
from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc as gemm, view_w4a8_moe_hipc_weight_n32_layout as view
from deepgemm.configs.w4a8_masked_hipc import select_w4a8_hipc_masked_config as config
torch.manual_seed(1225)
torch.set_default_device('cuda')
start=time.monotonic()
order=np.array(json.loads(Path('balance.json').read_text()))
counts=[]
for step in [256]:
    x=np.take_along_axis(read(step),order[None,:,:],axis=2).reshape(-1,16,16)
    x=x[np.arange(len(x)),x.sum(-1).argmax(-1)]
    for idx in [33,120,350,560,2300,3700,5800,6700,7700,8100,9200,9700]:
        counts.append(torch.tensor((x[idx]*3+1)//2,dtype=torch.int32))
e,m=16,512
for n,k in [(4096,6144),(6144,2048)]:
    a=(torch.randint(-127,128,(e,m,k),dtype=torch.int8),torch.rand(e,m,1)/100)
    b=(torch.randint(-127,128,(e,n,k//2),dtype=torch.int8),torch.rand(e,n,1)/100)
    out=torch.empty(e,m,n,dtype=torch.bfloat16)
    params=[]
    for h in (64,1,4,8,14,16,24,32,48,80,96,128,192):
        p=config(h,n,k,e)
        if p not in params: params.append(p)
    for j,c in enumerate(counts):
        check()
        print('counts',j,c.tolist())
        mask=torch.arange(m)[None,:]<c[:,None]
        for p in params:
            if time.monotonic()-start>65: raise SystemExit('timeout')
            out.zero_()
            def fn():
                gemm(a,b,out,c,64,config=p)
            fn()
            if p is params[0]:
                ref=out[mask]
            if not torch.equal(ref,out[mask]):
                print('rejected',p)
                continue
            graph=torch.cuda.CUDAGraph()
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                with torch.cuda.graph(graph,stream=stream):
                    for _ in range(24): fn()
                graph.replay()
                u,v=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                u.record()
                for _ in range(3): graph.replay()
                v.record()
                v.synchronize()
            print(n,j,p['MODE'],p.get('PERSISTENT_MULTIPLIER',0),round(u.elapsed_time(v)*1000/72,2))
