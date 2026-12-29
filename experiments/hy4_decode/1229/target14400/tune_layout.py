"""Vary the intermediate strides and merge CTA order without changing reductions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location, module_from_spec
import itertools
import sys

root=Path('high66/hcu_vllm_das')
base=(root/'block_mla.py').read_text()
merge=(root/'merge2.py').read_text()
def layout(group,pad,adjacent):
    assert group in (1,4,16,32)
    stride=512+pad
    s=base.replace('    from .merge2 import _merge2','')
    s=s.replace('new_empty(rows*parts,32,512)',f'new_empty(rows*parts,32,{stride})')
    s=s.replace('V+p*16384+h[:,None]*512+',f'V+((p//{group}*32+h[:,None])*{group}+p%{group})*{stride}+')
    m=merge.replace('i[:, None] * 512',f'((i[:, None]//1024*32+head)*32+(i[:, None]//32%32)) * {stride}' if group==32 else
                    f'((i[:, None]//{32*group}*32+head)*{group}+i[:, None]//32%{group}) * {stride}')
    if adjacent:
        s=s.replace('32,rows,2','2,32,rows')
        m=m.replace('tl.program_id(0)','HEAD_ID').replace('tl.program_id(1)','tl.program_id(2)').replace('HEAD_ID','tl.program_id(1)')
        m=m.replace('if tl.program_id(2)','if tl.program_id(0)').replace('cols = tl.program_id(2)','cols = tl.program_id(0)')
    return m+'\n'+s

if __name__=='__main__':
    import torch
    import tune_reuse72 as probe
    from hcu_vllm_das.block_mla import fused
    probe.check()
    rows=int(sys.argv[1])
    assert rows in (48,54,60,66)
    probe.torch,probe.fused=torch,fused
    torch.manual_seed(1229+rows)
    probe.kv=torch.randn(rows//6*125000,1,576,device='cuda',dtype=torch.bfloat16)
    probe.q=torch.randn(rows,32,576,device='cuda',dtype=torch.bfloat16)
    probe.sink=torch.randn(32,device='cuda')
    probe.ids=torch.empty(rows,1,2048,device='cuda',dtype=torch.int32)
    probe.counts=torch.empty(rows,device='cuda',dtype=torch.int32)
    probe.offset=(torch.arange(rows//6,device='cuda',dtype=torch.int32)*125000).view(-1,1,1)
    with TemporaryDirectory(dir='.') as d:
        variants=itertools.product((1,4,16,32),(0,16,32,64),(False,True))
        for i,params in enumerate(variants):
            path=Path(d)/f'layout_{i}.py'
            path.write_text(layout(*params))
            spec=spec_from_file_location(path.stem,path)
            mod=module_from_spec(spec)
            spec.loader.exec_module(mod)
            pair=list(probe.time_case(mod.fused))
            if len(pair)==2:
                print(params,pair,round(max(t/s for s,t in pair),4),'exact')
            else:
                print(params,'rejected')
    print('complete',rows)
