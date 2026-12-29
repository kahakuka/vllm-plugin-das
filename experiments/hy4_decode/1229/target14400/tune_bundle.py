"""Reuse Q across consecutive 64-key blocks or group sibling rows for K locality."""
from pathlib import Path
import itertools
from importlib.util import spec_from_file_location, module_from_spec
from tempfile import TemporaryDirectory
import sys

def bundle(group,stripe,stages,unroll):
    s=Path('high66/hcu_vllm_das/block_mla.py').read_text()
    s=s.replace('from .merge2','from hcu_vllm_das.merge2')
    s=s.replace('rows*parts,)]','rows*parts//'+str(group)+',)]')
    a=s.index('    p=tl.program_id(0)')
    b=s.index('    h=tl.arange',a)
    c=s.index('    ids=tl.load',b)
    d=s.index('def fused(',c)
    body=s[c:d].replace('    q=Q+r*sq+h[:,None]*sh\n','')
    split=32//group
    width=split//stripe
    head=f'''    pid=tl.program_id(0)
    r=pid//{6*split}*6+pid//{width}%6
    base=r*32+(pid//{width*6}%{stripe}*{width}+pid%{width})*{group}
'''
    head+=s[b:c]+'    q=Q+r*sq+h[:,None]*sh\n'
    loop=f'tl.static_range({group})' if unroll else f'tl.range(0,{group},num_stages={stages})'
    head+='    for off in '+loop+':\n        p=base+off\n'
    return s[:a]+head+'\n'.join('    '+line if line else '' for line in body.splitlines())+'\n\n'+s[d:]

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
        variants=[(1,stripe,1,True) for stripe in (2,4,8,16,32)]
        variants+=list(itertools.product((2,4,8),(1,4),(1,2),(False,)))
        variants+=[(2,stripe,1,True) for stripe in (1,4)]
        for i,params in enumerate(variants):
            path=Path(d)/f'bundle_{i}.py'
            path.write_text(bundle(*params))
            spec=spec_from_file_location(path.stem,path)
            mod=module_from_spec(spec)
            spec.loader.exec_module(mod)
            pair=list(probe.time_case(mod.fused))
            if len(pair)==2:
                print(params,pair,round(max(t/s for s,t in pair),4),'exact')
            else:
                print(params,'rejected')
    print('complete',rows)
