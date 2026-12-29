"""Vary QK and value tile widths per segment, preserving all reduction orders."""
from importlib.util import spec_from_file_location, module_from_spec
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

def variant(widths,order):
    assert sum(widths)==512 and sorted(order)==list(range(len(widths)))
    src=Path('joint72/hcu_vllm_das/block_mla.py').read_text().replace('from .merge2','from hcu_vllm_das.merge2')
    a=src.index('    keys=()')
    b=src.index('    logits=tl.where',a)
    c=src.index('    for i in tl.static_range',b)
    d=src.index('\ndef fused(',c)
    body=src[:a]
    for j,width in enumerate(widths):
        body+=f'''    col{j}={sum(widths[:j])}+tl.arange(0,{width})
    key{j}=tl.load(k+col{j}[None,:])
    logits=tl.dot(tl.load(q+col{j}[None,:]),tl.trans(key{j}),logits)
'''
    body+=src[b:c]
    for j in order:
        body+=f'''    out=tl.dot(norm,key{j})
    tl.store(V+p*16384+h[:,None]*512+col{j}[None,:],out)
'''
    return body+src[d:]

if __name__=='__main__':
    import torch
    import tune_reuse72 as probe
    from hcu_vllm_das.block_mla import fused
    probe.check()
    rows=int(sys.argv[1])
    assert rows in (60,66,72)
    probe.torch,probe.fused=torch,fused
    torch.manual_seed(321+rows)
    probe.kv=torch.randn(rows//6*125000,1,576,device='cuda',dtype=torch.bfloat16)
    probe.q=torch.randn(rows,32,576,device='cuda',dtype=torch.bfloat16)
    probe.sink=torch.randn(32,device='cuda')
    probe.ids=torch.empty(rows,1,2048,device='cuda',dtype=torch.int32)
    probe.counts=torch.empty(rows,device='cuda',dtype=torch.int32)
    probe.offset=(torch.arange(rows//6,device='cuda',dtype=torch.int32)*125000).view(-1,1,1)
    best=(1.,None)
    with TemporaryDirectory(dir='.') as d:
        variants=[(128,)*4,(64,64,128,128,128),(128,128,128,64,64),
                  (64,128,128,128,64),(64,64,128,256),(256,128,64,64),
                  (128,256,128),(128,128,256),(256,128,128)]
        for i,widths in enumerate(variants):
            order=tuple(range(len(widths)))
            cases=[order,order[::-1],order[1:]+order[:1],order[::2]+order[1::2]]
            if i==0:cases=list(permutations(order))[1:]
            for j,reorder in enumerate(cases):
                path=Path(d)/f'seg{i}_{j}.py'
                path.write_text(variant(widths,reorder))
                spec=spec_from_file_location(path.stem,path)
                mod=module_from_spec(spec)
                spec.loader.exec_module(mod)
                times=list(probe.time_case(mod.fused))
                if len(times)!=2:
                    print('excluded',widths,reorder)
                    continue
                ratio=max(new/old for old,new in times)
                print('exact',widths,reorder,times,round(ratio,5))
                if ratio<best[0]:best=(ratio,(widths,reorder))
    print('complete',rows,best)
