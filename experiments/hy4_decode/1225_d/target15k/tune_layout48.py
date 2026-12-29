"""Compare exact sparse attention reductions with different partial-output strides."""
import difflib
import importlib
from pathlib import Path
from statistics import median
import sys
import tempfile

from lease import check


def layout(group, pad):
    assert group in (1, 2, 4, 8, 16, 32) and pad in (0, 16, 64, 512)
    for name in ('block_mla', 'merge2'):
        rel = 'hcu_vllm_das/' + name + '.py'
        src = (Path('agmask48') / rel).read_text()
        if name == 'block_mla':
            offset = f'(p//{group}*32*{group}+h[:,None]*{group}+p%{group})*512+p//{group}*{pad}'
            dst = src.replace('p*16384+h[:,None]*512', offset)
            dst = dst.replace('rows*parts,32,512)', f'rows*parts//{group},{16384*group+pad})')
        else:
            offset = f'(i[:,None]//{32*group}*{32*group}+head*{group}+i[:,None]//32%{group})*512+i[:,None]//{32*group}*{pad}'
            dst = src.replace('i[:, None] * 512', offset)
        assert src != dst
        yield rel, src, dst


def bench():
    import torch
    from hcu_vllm_das.block_mla import fused
    check()
    torch.manual_seed(318)
    kv = torch.randn(8 * 125000, 1, 576, device='cuda', dtype=torch.bfloat16)
    variants = {'base': fused}
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        sys.path.insert(0, tmp)
        for group, pad in [(1, 16), (1, 64), (1, 512), (2, 0), (4, 0), (8, 0), (16, 0), (32, 0)]:
            tag = f'g{group}p{pad}'
            directory = Path(tmp) / tag
            directory.mkdir()
            for rel, _, dst in layout(group, pad):
                (directory / Path(rel).name).write_text(dst)
            variants[tag] = importlib.import_module(tag+'.block_mla').fused
        for case in range(4):
            check()
            q = kv.new_empty(48,32,576).normal_()
            ids = torch.randint(122112,(8,6,2048),device='cuda',dtype=torch.int32)
            if case & 1:
                ids[:,1:,:1024] = ids[:,:1,:1024].clone()
            ids += torch.arange(8,device='cuda',dtype=torch.int32)[:,None,None]*125000
            ids = ids.view(48,1,2048)
            sink = torch.randn(32,device='cuda') if case & 2 else None
            counts = None if case < 2 else torch.full((48,),2048,device='cuda',dtype=torch.int32)
            def run(fn):
                return fn(q,kv,ids,256**-.5,sink,64,128,2,True,None,counts)
            graphs = {}
            for tag, fn in variants.items():
                run(fn)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = run(fn)
                graphs[tag] = (g, out)
            for i in range(4):
                q.normal_()
                ids[0,0,0] = -1
                if counts is not None:
                    counts.random_(0,2049) if i<3 else counts.fill_(2048)
                ref = run(fused)
                for tag, (g, out) in graphs.items():
                    g.replay()
                    assert all(a.equal(b) for a,b in zip(ref,out)), (case,tag,i)
            samples = {tag: [] for tag in graphs}
            a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for i in range(6):
                for tag in list(graphs)[::(-1)**i]:
                    g = graphs[tag][0]
                    g.replay()
                    a.record()
                    for _ in range(24):
                        g.replay()
                    b.record()
                    b.synchronize()
                    samples[tag].append(a.elapsed_time(b)*1000/24)
            print('exact',case,{tag:round(median(v),2) for tag,v in samples.items()},flush=True)


if __name__ == '__main__':
    if len(sys.argv)==1:
        bench()
    else:
        for rel,src,dst in layout(*map(int,sys.argv[1:])):
            sys.stdout.writelines(difflib.unified_diff(src.splitlines(True),dst.splitlines(True),
                                                       'a/'+rel,'b/'+rel,n=0))
