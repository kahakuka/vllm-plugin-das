"""Test Wider K tiles and cache modifiers for D576 decode."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location, module_from_spec
import tune_reuse72 as probe
from hcu_vllm_das.block_mla import fused
import torch

probe.check()
rows=int(sys.argv[1])
assert rows in (48,54,72)
probe.torch,probe.fused=torch,fused
torch.manual_seed(3041+rows)
probe.kv=torch.randn(rows//6*125000,1,576,device='cuda',dtype=torch.bfloat16)
probe.q=torch.randn(rows,32,576,device='cuda',dtype=torch.bfloat16)
probe.sink=torch.randn(32,device='cuda')
probe.ids=torch.empty(rows,1,2048,device='cuda',dtype=torch.int32)
probe.counts=torch.empty(rows,device='cuda',dtype=torch.int32)
probe.offset=(torch.arange(rows//6,device='cuda',dtype=torch.int32)*125000).view(-1,1,1)
source=Path('tiled72/hcu_vllm_das/block_mla.py').read_text().replace('from .merge2','from hcu_vllm_das.merge2')
def variant(d,warps,forward,reuse,cache):
    src=source.replace('rows==72 and d==128,num_warps=warps',f'{forward},num_warps={warps}')
    src=src.replace('counts,n,d,reuse,',f'counts,n,{d},{reuse},')
    src=src.replace('matrix_instr_nonkdim=16 if d==128 and rows in (48,54,60,66,72) else 0','matrix_instr_nonkdim=16')
    for loc in ['k+512+d[None,:]','k+cols[None,:]']:
        src=src.replace(f'tl.load({loc})',f'tl.load({loc},cache_modifier="{cache}")')
    return src
with TemporaryDirectory(dir='.') as d:
    variants=[(128,2,f,True,c) for f in (True,False) for c in ('','.cg','.ca')]
    variants += [(256,w,f,u,c) for w in (2,4) for f in (True,False) for u in (True,False) for c in ('','.cg')]
    for i,params in enumerate(variants):
        probe.check()
        path=Path(d)/f'width_{i}.py'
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
