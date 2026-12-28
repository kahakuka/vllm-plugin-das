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
for step in [512,768,1024]:
    x=np.take_along_axis(read(step),order[None,:,:],axis=2).reshape(-1,16,16)
    x=x[np.arange(len(x)),x.sum(-1).argmax(-1)]
    for idx in [120,560,5800,6700]:
        counts.append(torch.tensor(x[idx],dtype=torch.int32))
e,m=16,512
for n,k in [(4096,6144),(6144,2048)]:
    a=(torch.randint(-127,128,(e,m,k),dtype=torch.int8),torch.rand(e,m,1)/100)
    b=(torch.randint(-127,128,(e,n,k//2),dtype=torch.int8),torch.rand(e,n,1)/100)
    raw=view(b[0])
    flat=raw.view(e,n,k//2)
    assert flat.data_ptr()==b[0].data_ptr()
    for c in counts:
        check()
        ref=torch.zeros(e,m,n,dtype=torch.bfloat16)
        gemm(a,(raw,b[1]),ref,c,64)
        for mode,mult in [(1322,4 if n==4096 else 8),(1642,4),(1070,0)]:
            if mode==1070 and n!=4096: continue
            out=torch.zeros_like(ref)
            gemm(a,(flat,b[1]),out,c,64,config={'MODE':mode,'PERSISTENT_MULTIPLIER':mult})
            valid=torch.arange(m)[None,:]<c[:,None]
            assert torch.equal(ref[valid],out[valid]),(n,mode,mult)
    print(n,len(counts),'matched')
