from pathlib import Path
raw=Path('tp2rs/hcu_vllm_das/split_mla.py').read_text().split('def split(')[0]
raw=raw.replace('def _merge(', 'def _merge2(').replace('SINK: tl.constexpr):','SINK: tl.constexpr, BLOCK: tl.constexpr, HEAD_FIRST: tl.constexpr):')
raw=raw.replace('    row = tl.program_id(0)\n    head = tl.program_id(1)','''    if HEAD_FIRST:
        row = tl.program_id(1)
        head = tl.program_id(0)
    else:
        row = tl.program_id(0)
        head = tl.program_id(1)''').replace('    cols = tl.arange(0, 512)','    cols = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)')
raw=raw.replace('    tl.store(OM','    if tl.program_id(2) == 0:\n        tl.store(OM').replace('    tl.store(OL','        tl.store(OL')
Path('merge2.py').write_text(raw)
src=Path('bench_mla.py').read_text().split('for n in [64,128,32]:')[0]
src=src.replace("HIP_VISIBLE_DEVICES']='0'","HIP_VISIBLE_DEVICES']='3'")
src+="""
from merge2 import _merge2
for n in [64,128]:
    parts=2048//n
    v=q.new_empty(rows*parts,32,512)
    m=q.new_empty((rows*parts,32),dtype=torch.float32)
    l=torch.empty_like(m)
    out=q.new_empty(rows,32,512)
    om,ol=m.new_empty(rows,32),l.new_empty(rows,32)
    _partial[(rows*parts,)](q,kv,ids,v,m,l,s,q.stride(0),q.stride(1),kv.stride(0),ids.stride(0),kv.shape[0],n,64,True,num_warps=2,num_stages=1)
    for block,w,h in itertools.product([512,256,128],[1,2,4,8],[True,False]):
        check()
        def run():
            grid=(32,rows,512//block) if h else (rows,32,512//block)
            return _merge2[grid](v,m,l,sink,out,om,ol,parts,True,block,h,num_warps=w)
        mod=run()
        err=((out.float()-ref).norm()/ref.norm()).item()
        assert err<.005 and out[0].abs().sum()==0
        print(n,block,w,h,bench(run),round(err,6),mod.n_regs,mod.n_spills)
"""
Path('bench_merge.py').write_text(src)
