"""Use the fixed frequency GPU timer for the IPC watchdog. Keep a bounded wait."""
from pathlib import Path
import subprocess

s=Path('peer19.hip').read_text()
a=s.index('    auto start=clock64();')
b=s.index('\n}',a)
s=s[:a]+'''    unsigned long long start=__builtin_amdgcn_s_memrealtime();
    while(recv[j]<step){
        unsigned long long now=__builtin_amdgcn_s_memrealtime();
        if(now>=start && now-start>200000000ull) __builtin_trap();
    }'''+s[b:]
s+="""
__global__ void timer_samples(unsigned long long* p) {
    p[0]=__builtin_amdgcn_s_memrealtime();
    p[1]=clock64();
}
extern "C" int sample_timers(unsigned long long* dst,hipStream_t stream) {
    timer_samples<<<1,1,0,stream>>>(dst);
    return hipGetLastError();
}
"""
assert 'clock64()-start' not in s
Path('peer20.hip').write_text(s)
for name in ['peer19.py','check_peer19.py','route19.py']:
    s=Path(name).read_text().replace('peer19','peer20').replace('route19','route20')
    if name=='check_peer19.py':
        s=s.replace('cap=66','cap=72').replace('(66,0.)','(72,0.)').replace('values=run(66','values=run(72')
        line='        probe(buf,cap,rank)'
        assert s.count(line)==1
        s=s.replace(line,'''        import ctypes as C
        import time
        lib=C.CDLL(str(Path("libpeer20.so").resolve()))
        sample=lib.sample_timers
        sample.argtypes=[C.c_void_p,C.c_void_p]
        buf_t=torch.empty(2,dtype=torch.int64,device='cuda')
        def read():
            assert sample(buf_t.data_ptr(),stream.cuda_stream)==0
            return (*buf_t.tolist(),time.monotonic())
        read()
        a,b,t=read()
        time.sleep(.2)
        x,y,u=read()
        mhz=(x-a)/(u-t)/1e6
        print("timer MHz",rank,round(mhz,2),round((y-b)/(u-t)/1e6,2),flush=True)
        assert 24<mhz<26, mhz
'''+line)
    p=Path(name.replace('19','20'))
    compile(s,str(p),'exec')
    p.write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer20.hip -o libpeer20.so'.split(),check=True)
