"""Choose channelwise hipBLASLt solutions on a rotating bank of 16 weights."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from statistics import median
import shutil
import sys
from tempfile import TemporaryDirectory

def adapter(folder):
    src=Path('join66/hcu_adapter/kernels/int8_scaled_mm_cpp.cpp')
    code=src.read_text()
    before='        Handle tuning_handle;'
    after='''        void* buffer=nullptr;
        const size_t bytes=size_t(n)*k;
        hip_check(hipMalloc(&buffer,16*bytes));
        std::unique_ptr<void,decltype(&hipFree)> bank(buffer,hipFree);
        for(int i=0;i<16;++i)
            hip_check(hipMemcpyAsync(static_cast<char*>(buffer)+i*bytes,w,bytes,hipMemcpyDeviceToDevice,stream));
        Handle tuning_handle;'''
    for a,b in [(before,after),
                ('const std::string& filename,bool persist)', 'const std::string& filename,bool persist,int n,int k)'),
                ('filename,allow_tune==2);','filename,allow_tune==2,n,k);'),
                ('run(tuning_handle.value,candidate,a,w,out,tuning_stream);',
                 'run(tuning_handle.value,candidate,a,static_cast<char*>(buffer)+i*bytes,out,tuning_stream);')]:
        assert code.count(a)==1,a
        code=code.replace(a,b)
    path=folder/src.name
    path.write_text(code)
    py=path.with_suffix('.py')
    shutil.copy2(src.with_suffix('.py'),py)
    spec=spec_from_file_location('cold_mm',py)
    mm=module_from_spec(spec)
    spec.loader.exec_module(mm)
    mm._library().plan_root=folder/'plans'
    return mm

def bench(g):
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    g.replay()
    a.record()
    for _ in range(10):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/160

def test(m,n,k):
    check()
    w=torch.randint(-127,128,(16,n,k),device='cuda',dtype=torch.int8)
    a=torch.randint(-127,128,(m,k),device='cuda',dtype=torch.int8)
    sa=torch.rand(m,1,device='cuda')*.02
    sw=torch.rand(n,1,device='cuda')*.02
    graphs=[]
    for module in (base,cold):
        f=module.try_scaled_mm
        if module is cold:
            assert f(a,w[0],sa,sw,tune=True) is not None
        # Only an ordinary eager invocation provisions graph-capture handles.
        assert f(a,w[0],sa,sw) is not None
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            result=[f(a,x,sa,sw) for x in w.unbind()]
        assert all(y is not None for y in result)
        graphs.append((g,result))
    samples=[[],[]]
    for j in range(9):
        a.random_(-127,128)
        sa.uniform_(0,.02)
        sw.uniform_(0,.02)
        if j==1:sa.zero_()
        if j==2:a.fill_(-127)
        if j==3:sa.fill_(1.)
        for idx in (j%2,1-j%2):
            samples[idx].append(bench(graphs[idx][0]))
        if not all(x.equal(y) for x,y in zip(graphs[0][1],graphs[1][1])):
            print('mismatch',m,n,k)
            return
    t,u=map(median,samples)
    worst=max(v/p for p,v in zip(*samples))
    print('verified',m,n,k,round(t,3),round(u,3),round(u/t,4),round(worst,4))
    if u/t<.96 and worst<.99:
        f=cold._library().plan_root/'gfx938_64'/f'{m}_{n}_{k}.plan'
        root=Path('lt_cold')/f.parent.name
        root.mkdir(exist_ok=True,parents=True)
        shutil.copy2(f,root/f.name)
        print('selected',f.name)

if __name__=='__main__':
    import torch
    from lease import check
    from hcu_adapter.kernels import int8_scaled_mm_cpp as base
    check()
    n,k=map(int,sys.argv[1:])
    torch.manual_seed(793)
    with TemporaryDirectory(dir='.') as d:
        cold=adapter(Path(d).resolve())
        for m in ((27,30,33) if n==4096 else (54,60,66,72)):
            test(m,n,k)
    print('complete',n,k)
