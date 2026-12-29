"""Test 16-head blocks for D576 decode."""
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
with TemporaryDirectory(dir='.') as d:
    for adjacent in (True,False):
        for warps in (1,2,4):
            for forward in (True,False):
                probe.check()
                ps,hs=('idx//2','idx%2') if adjacent else ('idx//64*32+idx%32','idx//32%2')
                src=source.replace('p=tl.program_id(0)',f'idx=tl.program_id(0)\n    p={ps}')
                src=src.replace('h=tl.arange(0,32)',f'h=({hs})*16+tl.arange(0,16)')
                src=src.replace('[(rows*parts,)]','[(2*rows*parts,)]')
                src=src.replace('rows==72 and d==128,num_warps=warps',f'{forward},num_warps={warps}')
                path=Path(d)/('h%d_%d_%d.py'%(adjacent,warps,forward))
                path.write_text(src)
                spec=spec_from_file_location(path.stem,path)
                mod=module_from_spec(spec)
                spec.loader.exec_module(mod)
                pair=list(probe.time_case(mod.fused))
                if len(pair)==2:
                    print((adjacent,warps,forward),pair,round(max(t/s for s,t in pair),4),'exact')
                else:
                    print((adjacent,warps,forward),'rejected')
print('complete',rows)
