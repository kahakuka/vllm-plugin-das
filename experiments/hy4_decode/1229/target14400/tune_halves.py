"""Keep the softmax over 64 keys. Issue two 32-key products in the same CTA."""
from importlib.util import spec_from_file_location, module_from_spec
import itertools
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

def variant(warps, interleave, split_v, forward, trans):
    s=Path('join66/hcu_vllm_das/block_mla.py').read_text().replace('from .merge2','from hcu_vllm_das.merge2')
    a=s.index('    k=KV')
    b=s.index('    logits=tl.where',a)
    c=s.index('    for i in tl.static_range',b)
    d=s.index('        tl.store(V+',c)
    body='''    q=Q+r*sq+h[:,None]*sh
    d=tl.arange(0,64)
    loc0,loc1=tl.split(tl.trans(tl.reshape(tl.where(valid,ids,0),(2,32))))
    rope=tl.load(q+512+d[None,:])
'''
    for t in (0,1):
        body+=f'''    k{t}=KV+loc{t}[:,None]*sk
    log{t}=tl.dot(rope,tl.trans(tl.load(k{t}+512+d[None,:])))
'''
    for j,t in sorted(itertools.product(range(4),range(2)),key=lambda p:p if interleave else p[::-1]):
        name=f'v{j}{t}'
        body+=f'''    col={128*j}+tl.arange(0,128)
    {name}=tl.load(k{t}+col[None,:])
    log{t}=tl.dot(tl.load(q+col[None,:]),tl.trans({name}),log{t})
'''
    body+='''    logits=tl.reshape(tl.permute(tl.join(log0,log1),(0,2,1)),(32,64))
'''+s[b:c]
    if split_v:
        body+='    w0,w1=tl.split(tl.permute(tl.reshape(norm,(32,2,32)),(0,2,1)))\n'
    for j in (range(4) if forward else reversed(range(4))):
        body+=f'    cols={j*128}+tl.arange(0,128)\n'
        if split_v:
            for t in (0,1):
                prod=f'tl.trans(v{j}{t}),tl.trans(w{t})' if trans else f'w{t},v{j}{t}'
                body+=f'    out=tl.dot({prod}'+(',out' if t else '')+')\n'
            if trans:
                body+='    out=tl.trans(out)\n'
        else:
            body+=f'    value=tl.reshape(tl.permute(tl.join(v{j}0,v{j}1),(2,0,1)),(64,128))\n'
            body+='    out='+('tl.trans(tl.dot(tl.trans(value),tl.trans(norm)))' if trans else 'tl.dot(norm,value)')+'\n'
        body+='    tl.store(V+p*16384+h[:,None]*512+cols[None,:],out)\n'
    return (s[:a]+body+'\n'+s[s.index('def fused(',d):]).replace('num_warps=warps',f'num_warps={warps}')

import tune_reuse72 as probe
from hcu_vllm_das.block_mla import fused
import torch

probe.check()
rows=int(sys.argv[1])
assert rows in (48,54,60,66)
probe.torch,probe.fused=torch,fused
torch.manual_seed(3041+rows)
probe.kv=torch.randn(rows//6*125000,1,576,device='cuda',dtype=torch.bfloat16)
probe.q=torch.randn(rows,32,576,device='cuda',dtype=torch.bfloat16)
probe.sink=torch.randn(32,device='cuda')
probe.ids=torch.empty(rows,1,2048,device='cuda',dtype=torch.int32)
probe.counts=torch.empty(rows,device='cuda',dtype=torch.int32)
probe.offset=(torch.arange(rows//6,device='cuda',dtype=torch.int32)*125000).view(-1,1,1)
with TemporaryDirectory(dir='.') as d:
    import itertools
    variants=itertools.product((2,4),(True,False),(True,False),(True,False),(False,True))
    for i,params in enumerate(variants):
        probe.check()
        path=Path(d)/f'halves_{i}.py'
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
