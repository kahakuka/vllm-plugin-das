"""Reorder only the BF16 partial storage. Keep the exact D576 reduction tree."""
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location, module_from_spec

def source(chunk,head,extent):
    assert chunk in (64,128,256,512) and extent in (1,2,4,8,16,32) and 32%extent==0
    src=Path('twin72/hcu_vllm_das')
    a=(src/'block_mla.py').read_text().replace('    from .merge2 import _merge2','')
    b=(src/'merge2.py').read_text()
    def address(p,h,c):
        group=f'(({p})//{extent}*{512//chunk}+({c})//{chunk})'
        sub=f'(({h})*{extent}+({p})%{extent})' if head else f'(({p})%{extent}*32+({h}))'
        return f'V+({group}*{extent*32}+{sub})*{chunk}+({c})%{chunk}'
    x='V+p*16384+h[:,None]*512+cols[None,:]'
    y='V + i[:, None] * 512 + cols[None, :]'
    assert x in a and y in b
    return b.replace(y,address('i[:, None]//32','head','cols[None, :]'))+'\n'+a.replace(x,address('p','h[:,None]','cols[None,:]'))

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
        for chunk in (256,128,512,64):
            for head,extent in ((False,32),(True,32),(True,8),(True,4),(True,2),(False,1)):
                if chunk==512 and not head:
                    continue
                cfg=chunk,head,extent
                path=Path(d)/('layout%d_%d_%d.py'%cfg)
                path.write_text(source(*cfg))
                spec=spec_from_file_location(path.stem,path)
                mod=module_from_spec(spec)
                spec.loader.exec_module(mod)
                pair=list(probe.time_case(mod.fused))
                if len(pair)==2:
                    print(cfg,pair,round(max(t/s for s,t in pair),4),'exact')
                else:
                    print(cfg,'rejected')
    print('complete 72 layouts')
