"""Validate six-query MQA MFMA layout including the corrected last page."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import itertools
import sys

def flip(transpose, waves, pack, warps):
    s=Path("twin72/hcu_vllm_das/mqa6.py").read_text()
    if transpose:
        for h in [2,4]:
            s=s.replace(f"tl.dot(k,tl.trans(q{h}))",f"tl.trans(tl.dot(q{h},tl.trans(k)))")
    return s.replace("num_warps=warps,num_stages=stages)",f"num_warps={warps},num_stages=2,waves_per_eu={waves},kpack={pack})")

def test(b):
    import torch
    from vllm.platforms import current_platform
    from hcu_vllm_das.mqa_edges import exact6
    from lease import check
    check()
    fp8=current_platform.fp8_dtype()
    torch.manual_seed(142+b)
    length=135168
    cache=torch.empty(8192,64,132,device='cuda',dtype=torch.uint8)
    flat=cache.view(8192,-1)
    flat[:,:8192].view(fp8).copy_(torch.randn(8192,8192,device='cuda'))
    flat[:,8192:].view(torch.float32).uniform_(.05,.2)
    q=torch.randn(b,6,32,128,device='cuda').to(fp8)
    w=torch.randn(b*6,32,device='cuda')
    t=torch.randint(8192,(b,length//64),device='cuda',dtype=torch.int32)
    ref=torch.empty(b*6,length,device='cuda')
    out=torch.empty_like(ref)
    def time(g):
        a,z=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(32):g.replay()
        z.record()
        z.synchronize()
        return a.elapsed_time(z)*1000/32
    def compare(fn):
        ratios=[]
        for width in (1,6):
            c=torch.empty(b*width,device='cuda',dtype=torch.int32)
            c.fill_(122112)
            graphs=[]
            for f,dst in [(exact6,ref),(fn,out)]:
                f(q,cache,w,c,t,dst)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    f(q,cache,w,c,t,dst)
                graphs.append(g)
            for pos in (0,1,5,63,64,65,122111,122112,122113,122116,123188,135168):
                c.copy_(torch.arange(pos,pos+b*width,device='cuda',dtype=torch.int32).clamp_max_(length))
                ref.fill_(-999.)
                out.fill_(-999.)
                w.normal_()
                for g in graphs:g.replay()
                if not ref.equal(out):return None
            c.fill_(122115)
            ts=[]
            for i in range(5):
                x,y=graphs
                if i%2: u,v=time(x),time(y)
                else: v,u=time(y),time(x)
                ts.append(v/u)
            ratios.append(round(median(ts),4))
        return ratios
    with TemporaryDirectory(dir='.') as folder:
        for i,opt in enumerate(itertools.product((False,True),(0,2,3),(1,2),(4,8))):
            check()
            path=Path(folder)/f'order_{i}.py'
            path.write_text(flip(*opt)+'\n'+Path('twin72/hcu_vllm_das/mqa_edges.py').read_text().replace('from .mqa6 import run6',''))
            spec=spec_from_file_location(path.stem,path)
            mod=module_from_spec(spec)
            spec.loader.exec_module(mod)
            try:
                ratios=compare(mod.exact6)
            except mod.triton.runtime.errors.OutOfResources:
                ratios=None
            print(opt,ratios,max(ratios) if ratios else 'rejected',flush=True)
    print('complete',b)

if __name__=='__main__':
    test(int(sys.argv[1]))
