"""Try input operand order and vector loads without changing the 64-key softmax."""
from itertools import product
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import torch
from hcu_vllm_das.block_mla import fused
import tune_reuse72 as probe

rows=int(sys.argv[1])
assert rows in (48,54,60,66,72)
probe.torch,probe.fused=torch,fused
torch.manual_seed(3041+rows)
probe.kv=torch.randn(rows//6*125000,1,576,device='cuda',dtype=torch.bfloat16)
probe.q=torch.randn(rows,32,576,device='cuda',dtype=torch.bfloat16)
probe.sink=torch.randn(32,device='cuda')
probe.ids=torch.empty(rows,1,2048,device='cuda',dtype=torch.int32)
probe.counts=torch.empty(rows,device='cuda',dtype=torch.int32)
probe.offset=(torch.arange(rows//6,device='cuda',dtype=torch.int32)*125000).view(-1,1,1)
source=Path('forward54/hcu_vllm_das/block_mla.py').read_text().replace('from .merge2','from hcu_vllm_das.merge2')

def variant(kq,vt,forward,alignment,warps):
    src=source.replace('rows in (48,54,72) and d==128,num_warps=warps',f'{forward},num_warps={warps}')
    if kq:
        src=src.replace('tl.dot(tl.load(q+512+d[None,:]),tl.trans(tl.load(k+512+d[None,:])))',
                        'tl.dot(tl.load(k+512+d[None,:]),tl.trans(tl.load(q+512+d[None,:])))')
        src=src.replace('tl.dot(tl.load(q+cols[None,:]),tl.trans(kv),logits)',
                        'tl.dot(kv,tl.trans(tl.load(q+cols[None,:])),logits)\n    logits=tl.trans(logits)')
    if vt:
        src=src.replace('tl.dot(norm,value)','tl.trans(tl.dot(tl.trans(value),tl.trans(norm)))')
    if alignment:
        src=src.replace(']*sk',']*576').replace('q=Q+r*sq+h[:,None]*sh','q=Q+r*18432+h[:,None]*576')
    return src

with TemporaryDirectory(dir='.') as temp:
    for i,params in enumerate(product((True,False),(False,True),(True,False),(False,True),(2,4))):
        probe.check()
        path=Path(temp)/f'kq_{i}.py'
        path.write_text(variant(*params))
        spec=spec_from_file_location(path.stem,path)
        mod=module_from_spec(spec)
        spec.loader.exec_module(mod)
        pair=list(probe.time_case(mod.fused))
        if len(pair)==2:
            print(params,pair,round(max(t/s for s,t in pair),4),'exact')
        else:
            print(params,'rejected')
print('complete',rows)
