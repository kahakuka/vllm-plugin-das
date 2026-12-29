"""Validate six-query MQA layout choices including the corrected last page."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import itertools
import sys

def variant(swizzle,paired,static,stages):
    s=Path('join66/hcu_vllm_das/mqa6.py').read_text()
    if swizzle:
        s=s.replace('b=tl.program_id(0)','b=tl.program_id(1)').replace('tl.program_id(1)*64','tl.program_id(0)*64').replace('[(b,splits)]','[(splits,b)]')
    if static:
        s=s.replace('sqb,sqn,sqh,sk,sw,st,so,',','.join(k+':tl.constexpr' for k in 'sqb sqn sqh sk sw st so'.split())+',')
    if paired:
        a=s.index('    h4=')
        b=s.index('    for i in tl.range',a)
        c=s.index('        a=tl.maximum',b)
        d=s.index('def run6',c)
        q='    d=tl.arange(0,128)\n'
        y=''
        for j in range(3):
            q+=f'''    h{j}={64*j}+tl.arange(0,64)
    q{j}=tl.load(Q+b*sqb+h{j}[:,None]//32*sqn+h{j}[:,None]%32*sqh+d[None,:])
    w{j}=tl.load(W+(row+h{j}//32)*sw+h{j}%32).to(tl.float32)
'''
            y+=f'''        v=tl.maximum(tl.dot(k,tl.trans(q{j})),0.)*w{j}[None,:]
        y=tl.sum(tl.reshape(v,(64,2,32)),axis=2)*sc[:,None]
        tl.store(O+col[:,None]+(row+{2*j}+tl.arange(0,2)[None,:])*so,y,mask=col[:,None]<end{j}[None,:])
'''
        q+='''    left,right=tl.split(tl.trans(tl.reshape(e4,(2,2))))
    end0=left
    end1=right
    end2=e2
'''
        s=s[:a]+q+s[b:c]+y+'\n'+s[d:]
    return s.replace('num_stages=stages)',f'num_stages={stages})')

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
        for i,opt in enumerate(itertools.product((False,True),(False,True),(False,True),(2,1,3))):
            check()
            path=Path(folder)/f'order_{i}.py'
            path.write_text(variant(*opt)+'\n'+Path('join66/hcu_vllm_das/mqa_edges.py').read_text().replace('from .mqa6 import run6',''))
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
