"""Measure partial K retention against the exact D576 graph, preserving split order."""
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from lease import check


def variant(retained, reverse, warps, trans):
    src = Path('wide72/hcu_vllm_das/block_mla.py').read_text()
    assert 0 <= retained <= 4
    src = src.replace('if REUSE:\n            keys+=',f'if j >= {4-retained}:\n            keys+=')
    if not reverse:
        src = src.replace('idx=512//D-1-i','idx=i')
    index = '3-i' if reverse else 'i'
    src = src.replace('if REUSE:\n            value=keys[512//D-1-i]',
                      f'if {index} >= {4-retained}:\n            value=keys[{index}-{4-retained}]')
    if trans:
        src = src.replace('out=tl.dot(norm,value)','out=tl.trans(tl.dot(tl.trans(value),tl.trans(norm)))')
    src = src.replace('from .merge2', 'from hcu_vllm_das.merge2')
    src = src.replace('num_warps=warps',f'num_warps={warps}')
    return src

def bench(g):
    for _ in range(4):
        g.replay()
    a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(40):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*25

def time_case(fn):
    check()
    def run(f):
        return f(q,kv,ids,256**-.5,sink,64,128,2,True,None,counts)
    for gtype in (0,1):
        if gtype:
            q.normal_()
            ids.random_(0,122112)
            ids.view(12,6,2048)[:,1:,:1536] = ids.view(12,6,2048)[:,:1,:1536].clone()
            ids.view(12,6,2048).add_(offset)
        else:
            ids.random_(0,122112)
            ids.view(12,6,2048).add_(offset)
        counts.random_(0,2049)
        counts[0]=0
        ids[1,0,0]=-1
        ref=run(fused)
        if not all(a.equal(b) for a,b in zip(run(fn),ref)):
            return None
        graphs=[]
        for f in (fused,fn):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out=run(f)
            graphs.append((g,out))
        counts.fill_(2048)
        q.normal_()
        ref=run(fused)
        ts=[[],[]]
        for r in range(4):
            for j in (r%2,1-r%2):
                g,out=graphs[j]
                ts[j].append(bench(g))
                if r==0 and not all(a.equal(b) for a,b in zip(out,ref)):
                    return None
        yield [round(median(t),3) for t in ts]

if __name__=='__main__':
    import torch
    from hcu_vllm_das.block_mla import fused
    check()
    torch.manual_seed(1229)
    kv=torch.randn(12*125000,1,576,device='cuda',dtype=torch.bfloat16)
    q=torch.empty(72,32,576,device='cuda',dtype=torch.bfloat16).normal_()
    sink=torch.randn(32,device='cuda')
    ids=torch.empty(72,1,2048,device='cuda',dtype=torch.int32)
    counts=torch.empty(72,device='cuda',dtype=torch.int32)
    offset=(torch.arange(12,device='cuda',dtype=torch.int32)*125000).view(12,1,1)
    best,ratio=None,.98
    with TemporaryDirectory(dir='.') as d:
        for w in (2,4):
            for reverse in (True,False):
                for tr in (False,True):
                    for n in (4,3,2,1,0):
                        if (w,reverse,tr,n)==(2,True,False,4):
                            continue
                        cfg=(n,reverse,w,tr)
                        path=Path(d)/('p%d%d%d%d.py'%cfg)
                        path.write_text(variant(*cfg))
                        spec=spec_from_file_location(path.stem,path)
                        module=module_from_spec(spec)
                        spec.loader.exec_module(module)
                        pair=list(time_case(module.fused))
                        if len(pair)!=2:
                            print(cfg,'rejected')
                            continue
                        score=max(t/s for s,t in pair)
                        print(cfg,pair,round(score,4),'exact')
                        if score<ratio:
                            best,ratio=cfg,score
    print('complete',best,ratio)
    Path('reuse72.tmp').write_text(json.dumps(best))
    Path('reuse72.tmp').replace('reuse72.json')
