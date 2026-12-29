"""Break power-of-two strides between D576 partials without changing arithmetic."""
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location, module_from_spec

def source(pad,rotate):
    src=Path('rapid72/hcu_vllm_das')
    a=(src/'block_mla.py').read_text().replace('    from .merge2 import _merge2','')
    b=(src/'merge2.py').read_text()
    stride=32*512+pad
    assert stride>=16384 and stride%32==0
    a=a.replace('v=q.new_empty(rows*parts,32,512)',f'v=q.new_empty(rows*parts,{stride})')
    head='((h[:,None]+p*'+str(rotate)+')%32)' if rotate else 'h[:,None]'
    head2='((head+(i[:, None]//32)*'+str(rotate)+')%32)' if rotate else 'head'
    a=a.replace('V+p*16384+h[:,None]*512',f'V+p*{stride}+{head}*512')
    b=b.replace('V + i[:, None] * 512',f'V + (i[:, None]//32)*{stride}+{head2}*512')
    return b+'\n'+a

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
        for cfg in [(32,0),(64,0),(128,0),(256,0),(512,0),(1024,0),(0,1),(0,3),(0,7),(0,13),(128,1),(256,3),(512,3)]:
            path=Path(d)/('pad%d_%d.py'%cfg)
            path.write_text(source(*cfg))
            spec=spec_from_file_location(path.stem,path)
            mod=module_from_spec(spec)
            spec.loader.exec_module(mod)
            pair=list(probe.time_case(mod.fused))
            if len(pair)==2:
                print(cfg,pair,round(max(t/s for s,t in pair),4),'exact')
            else:
                print(cfg,'rejected')
    print('complete 72 pads')
