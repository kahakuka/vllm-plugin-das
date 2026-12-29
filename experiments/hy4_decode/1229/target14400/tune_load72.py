"""Compare cache hints and contiguous 256/512-wide loads for D576 KV."""
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location, module_from_spec

def source(width, hint, warps, trans):
    src=Path('blend72/hcu_vllm_das/block_mla.py').read_text()
    src=src.replace('from .merge2','from hcu_vllm_das.merge2')
    src=src.replace('num_warps=warps',f'num_warps={warps}')
    extra=', cache_modifier=".cg"' if hint else ''
    src=src.replace('tl.load(k+512+d[None,:])','tl.load(k+512+d[None,:]'+extra+')')
    a=src.index('    keys=()')
    b=src.index('    logits=tl.where',a)
    ops=['    keys=()']
    def split(t,start,n):
        if n==128:
            ops.append(f'    keys+=({t},)')
            ops.append(f'    logits=tl.dot(tl.load(q+{start}+tl.arange(0,128)[None,:]),tl.trans({t}),logits)')
        else:
            ops.append(f'    {t}a,{t}b=tl.split(tl.permute(tl.reshape({t},(64,2,{n//2})),(0,2,1)))')
            split(t+'a',start,n//2)
            split(t+'b',start+n//2,n//2)
    for start in range(0,512,width):
        ops.append(f'    tile{start}=tl.load(k+{start}+tl.arange(0,{width})[None,:]{extra})')
        split('tile'+str(start),start,width)
    if trans:
        src=src.replace('out=tl.dot(norm,value)','out=tl.trans(tl.dot(tl.trans(value),tl.trans(norm)))')
    return src[:a]+'\n'.join(ops)+'\n'+src[b:]

if __name__=='__main__':
    import tune_reuse72 as probe
    from hcu_vllm_das.block_mla import fused
    import torch
    probe.check()
    probe.torch,probe.fused=torch,fused
    torch.manual_seed(2272)
    probe.kv=torch.randn(1500000,1,576,device='cuda',dtype=torch.bfloat16)
    probe.q=torch.randn(72,32,576,device='cuda',dtype=torch.bfloat16)
    probe.sink=torch.randn(32,device='cuda')
    probe.ids=torch.empty(72,1,2048,device='cuda',dtype=torch.int32)
    probe.counts=torch.empty(72,device='cuda',dtype=torch.int32)
    probe.offset=(torch.arange(12,device='cuda',dtype=torch.int32)*125000).view(-1,1,1)
    with TemporaryDirectory(dir='.') as d:
        for cfg in [(w,h,n,t) for w in (128,256,512) for h in (0,1) for n in (2,4) for t in (0,1)]:
            path=Path(d)/('load%d_%d_%d_%d.py'%cfg)
            path.write_text(source(*cfg))
            spec=spec_from_file_location(path.stem,path)
            mod=module_from_spec(spec)
            spec.loader.exec_module(mod)
            try:
                pair=list(probe.time_case(mod.fused))
            except Exception as exc:
                print(cfg,'error',str(exc)[-200:])
                continue
            if len(pair)==2:
                print(cfg,pair,round(max(t/s for s,t in pair),4),'exact')
            else:
                print(cfg,'rejected')
    print('complete 72 loads')
