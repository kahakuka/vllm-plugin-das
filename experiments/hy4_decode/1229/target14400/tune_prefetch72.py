"""Measure MFMA packing and occupancy for D576 decode."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location, module_from_spec
import tune_reuse72 as probe
from hcu_vllm_das.block_mla import fused
import torch

probe.check()
rows=int(sys.argv[1])
assert rows==72
probe.torch,probe.fused=torch,fused
torch.manual_seed(3041+rows)
probe.kv=torch.randn(rows//6*125000,1,576,device='cuda',dtype=torch.bfloat16)
probe.q=torch.randn(rows,32,576,device='cuda',dtype=torch.bfloat16)
probe.sink=torch.randn(32,device='cuda')
probe.ids=torch.empty(rows,1,2048,device='cuda',dtype=torch.int32)
probe.counts=torch.empty(rows,device='cuda',dtype=torch.int32)
probe.offset=(torch.arange(rows//6,device='cuda',dtype=torch.int32)*125000).view(-1,1,1)
source=Path('twin72/hcu_vllm_das/block_mla.py').read_text().replace('from .merge2','from hcu_vllm_das.merge2')
def variant(waves,kpack,warps,static,ahead):
    a='num_warps=warps,num_stages=1,'
    assert source.count(a)==1
    s=source.replace(a,f'num_warps={warps},num_stages=1,waves_per_eu={waves},kpack={kpack},')
    if static:
        s=s.replace('sq, sh, sk, si, size, Counts','sq:tl.constexpr, sh:tl.constexpr, sk:tl.constexpr, si:tl.constexpr, size, Counts')
    if ahead:
        start=s.index('    logits=tl.dot')
        end=s.index('    logits=tl.where',start)
        sched=['    keys=()']
        def prefetch(i):
            sched.append(f'    keys+=(tl.load(k+{i}*128+tl.arange(0,128)[None,:]),)')
        for i in range(ahead):
            prefetch(i)
        sched.append(s[start:s.index('\n',start)])
        for j in range(4):
            if j+ahead<4:
                prefetch(j+ahead)
            sched.append(f'    logits=tl.dot(tl.load(q+{j}*128+tl.arange(0,128)[None,:]),tl.trans(keys[{j}]),logits)')
        s=s[:start]+'\n'.join(sched)+'\n'+s[end:]
    return s
with TemporaryDirectory(dir='.') as d:
    import itertools
    variants=itertools.product((0,2,3),(1,2),(2,),(False,True),(0,1,2,4))
    for i,params in enumerate(variants):
        probe.check()
        path=Path(d)/f'wave_{i}.py'
        path.write_text(variant(*params))
        spec=spec_from_file_location(path.stem,path)
        mod=module_from_spec(spec)
        spec.loader.exec_module(mod)
        try:
            pair=list(probe.time_case(mod.fused))
        except Exception as exc:
            print(params,type(exc).__name__,str(exc)[:100])
            continue
        if len(pair)==2:
            print(params,pair,round(max(t/s for s,t in pair),4),'exact')
        else:
            print(params,'rejected')
print('complete',rows)
