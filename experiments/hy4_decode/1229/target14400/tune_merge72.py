"""Replay both D576 kernels with identical inputs while varying only the merge launch."""
import sys
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import tune_reuse72 as probe
import torch
from hcu_vllm_das.block_mla import fused

probe.check()
rows = int(sys.argv[1])
assert rows in (48, 72)
probe.torch, probe.fused = torch, fused
torch.manual_seed(897 + rows)
probe.kv=torch.randn(rows//6*125000,1,576,device='cuda',dtype=torch.bfloat16)
probe.q=torch.empty(rows,32,576,device='cuda',dtype=torch.bfloat16).normal_()
probe.sink=torch.randn(32,device='cuda')
probe.ids=torch.empty(rows,1,2048,device='cuda',dtype=torch.int32)
probe.counts=torch.empty(rows,device='cuda',dtype=torch.int32)
probe.offset=(torch.arange(rows//6,device='cuda',dtype=torch.int32)*125000).view(-1,1,1)
src=Path('tiled72/hcu_vllm_das/block_mla.py').read_text().replace('from .merge2','from hcu_vllm_das.merge2')
with TemporaryDirectory(dir='.') as d:
    for b in (128,256,512,64):
        for w in (1,2,4):
            for head in (True,False):
                cfg=b,w,head
                if cfg==(256,1,True):
                    continue
                grid='32,rows' if head else 'rows,32'
                path=Path(d)/('m%d%d%d.py'%cfg)
                path.write_text(src.replace('32,rows,2',f'{grid},{512//b}').replace(
                    '256,True,num_warps=1',f'{b},{head},num_warps={w}'))
                spec=spec_from_file_location(path.stem,path)
                mod=module_from_spec(spec)
                spec.loader.exec_module(mod)
                pair=list(probe.time_case(mod.fused))
                if len(pair)==2:
                    print(cfg,pair,round(max(t/s for s,t in pair),4),'exact')
                else:
                    print(cfg,'rejected')
print('complete',rows)
