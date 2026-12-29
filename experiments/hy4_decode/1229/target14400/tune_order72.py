"""Test grid order for adjacent DFly queries accessing the same request KV pages."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location, module_from_spec
import tune_reuse72 as probe
from hcu_vllm_das.block_mla import fused
import torch

probe.check()
rows=int(sys.argv[1])
assert rows in (48,72)
probe.torch,probe.fused=torch,fused
torch.manual_seed(3041+rows)
probe.kv=torch.randn(rows//6*125000,1,576,device='cuda',dtype=torch.bfloat16)
probe.q=torch.randn(rows,32,576,device='cuda',dtype=torch.bfloat16)
probe.sink=torch.randn(32,device='cuda')
probe.ids=torch.empty(rows,1,2048,device='cuda',dtype=torch.int32)
probe.counts=torch.empty(rows,device='cuda',dtype=torch.int32)
probe.offset=(torch.arange(rows//6,device='cuda',dtype=torch.int32)*125000).view(-1,1,1)
source=Path('tiled72/hcu_vllm_das/block_mla.py').read_text().replace('from .merge2','from hcu_vllm_das.merge2')
with TemporaryDirectory(dir='.') as d:
    for same in (6,3,2,1):
        for chunk in (1,2,4,8,16):
            if same==1 and chunk!=1:
                continue
            for align in (False,True):
                probe.check()
                if same==1 and not align:
                    continue
                src=source
                if same>1:
                    reorder=f'''idx=tl.program_id(0)
    base=idx//{32*same}*{32*same}
    within=idx%{32*same}
    p=base+within//{same*chunk}*{chunk}+within//{chunk}%{same}*32+within%{chunk}'''
                    assert sorted(i//(same*chunk)*chunk+i//chunk%same*32+i%chunk for i in range(32*same))==list(range(32*same))
                    src=src.replace('p=tl.program_id(0)',reorder)
                if align:
                    src=src.replace(']*sk',']*576').replace('q=Q+r*sq+h[:,None]*sh','q=Q+r*18432+h[:,None]*576')
                path=Path(d)/('g%d_%d_%d.py'%(same,chunk,align))
                path.write_text(src)
                spec=spec_from_file_location(path.stem,path)
                mod=module_from_spec(spec)
                spec.loader.exec_module(mod)
                pair=list(probe.time_case(mod.fused))
                if len(pair)==2:
                    print((same,chunk,align),pair,round(max(t/s for s,t in pair),4),'exact')
                else:
                    print((same,chunk,align),'rejected')
print('complete',rows)
