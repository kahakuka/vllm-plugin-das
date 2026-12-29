"""Interleave adjacent merge tiles, and test reusing a smaller BF16 scratch buffer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location, module_from_spec

def source(batch, adjacent, reverse):
    folder=Path('shard72/hcu_vllm_das')
    merge=(folder/'merge2.py').read_text()
    if adjacent:
        merge=merge.replace('head = tl.program_id(0)','head = tl.program_id(0) // 2')
        merge=merge.replace('tl.program_id(2)','(tl.program_id(0) % 2)')
    if reverse:
        merge=merge.replace('row = tl.program_id(1)','row = tl.num_programs(1) - 1 - tl.program_id(1)')
    src=(folder/'block_mla.py').read_text().split('def fused(')[0]
    return merge+'\n'+src+f'''
def fused(q,kv,ids,scale,sink,n,d,warps,reuse,out,counts=None):
    rows=q.shape[0]
    assert rows==72 and n==64 and d==128 and rows%{batch}==0
    parts=2048//n
    v=q.new_empty({batch}*parts,32,512)
    m=q.new_empty(({batch}*parts,32),dtype=torch.float32)
    l=torch.empty_like(m)
    if out is None:
        out=q.new_empty(rows,32,512)
    om,ol=m.new_empty(rows,32),l.new_empty(rows,32)
    for i in range(0,rows,{batch}):
        c=counts.view(-1)[i:] if counts is not None else None
        _partial[({batch}*parts,)](q[i:],kv,ids[i:],v,m,l,scale,q.stride(0),q.stride(1),kv.stride(0),ids.stride(0),
            kv.shape[0],c,n,d,reuse,True,num_warps=warps,num_stages=1,matrix_instr_nonkdim=16)
        _merge2[({64 if adjacent else 32},{batch},{1 if adjacent else 2})](v,m,l,sink,out[i:],om[i:],ol[i:],parts,sink is not None,256,True,num_warps=1)
    return out,om,ol
'''

if __name__=='__main__':
    import tune_reuse72 as probe
    from hcu_vllm_das.block_mla import fused
    import torch
    probe.check()
    probe.torch,probe.fused=torch,fused
    torch.manual_seed(272)
    probe.kv=torch.randn(1500000,1,576,device='cuda',dtype=torch.bfloat16)
    probe.q=torch.randn(72,32,576,device='cuda',dtype=torch.bfloat16)
    probe.sink=torch.randn(32,device='cuda')
    probe.ids=torch.empty(72,1,2048,device='cuda',dtype=torch.int32)
    probe.counts=torch.empty(72,device='cuda',dtype=torch.int32)
    probe.offset=(torch.arange(12,device='cuda',dtype=torch.int32)*125000).view(-1,1,1)
    with TemporaryDirectory(dir='.') as d:
        for batch in (72,36,24,18,12,9,6):
            for adjacent,reverse in ((True,True),(False,True),(True,False),(False,False)):
                cfg=batch,adjacent,reverse
                path=Path(d)/('cache%d_%d_%d.py'%cfg)
                path.write_text(source(*cfg))
                spec=spec_from_file_location(path.stem,path)
                mod=module_from_spec(spec)
                spec.loader.exec_module(mod)
                pair=list(probe.time_case(mod.fused))
                if len(pair)==2:
                    print(cfg,pair,round(max(t/s for s,t in pair),4),'exact')
                else:
                    print(cfg,'rejected')
    print('complete 72 cache')
