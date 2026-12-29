"""Read one query for two 64-key tiles, preserving independent softmax and merge."""
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location, module_from_spec


def source(width,warps,reuse):
    a=Path('return72/hcu_vllm_das/block_mla.py').read_text()
    a=a.replace('from .merge2','from hcu_vllm_das.merge2')
    a=a.replace('    m=tl.max(logits,axis=1)','''    logits=tl.reshape(logits,(32,2,64))
    part=p*2+tl.arange(0,2)
    pos=part[None,:]*32+h[:,None]
    m=tl.max(logits,axis=2)''')
    a=a.replace('[:,None])\n    total=tl.sum(exp,axis=1)','[:,:,None])\n    total=tl.sum(exp,axis=2)')
    a=a.replace('+p*32+h','+pos').replace('total,1.)[:,None]', 'total,1.)[:,:,None]')
    a=a.replace('out=tl.dot(norm,value)','out=tl.dot(tl.permute(norm,(1,0,2)),tl.reshape(value,(2,64,D)))')
    a=a.replace('p*16384+h[:,None]*512+cols[None,:]','part[:,None,None]*16384+h[None,:,None]*512+cols[None,None,:]')
    a=a.replace('[(rows*parts,)]','[(rows*parts//2,)]')
    a=a.replace('counts,n,d,reuse,rows in (48,54,60,66,72) and d==128,num_warps=warps',
                f'counts,128,{width},{reuse},True,num_warps={warps}')
    return a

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
        for cfg in [(w,n,r) for w in (128,64,256) for n in (4,2,8) for r in (True,False)]:
            probe.check()
            path=Path(d)/('dual%d_%d_%d.py'%cfg)
            path.write_text(source(*cfg))
            spec=spec_from_file_location(path.stem,path)
            mod=module_from_spec(spec)
            spec.loader.exec_module(mod)
            try:
                pair=list(probe.time_case(mod.fused))
            except Exception as e:
                print(cfg,type(e).__name__,str(e)[-180:])
                continue
            if len(pair)==2:
                print(cfg,pair,round(max(t/s for s,t in pair),4),'exact')
            else:
                print(cfg,'rejected')
    print('complete dual 72')
