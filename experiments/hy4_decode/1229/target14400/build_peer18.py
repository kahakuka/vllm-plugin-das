"""Send one destination-local byte per expert choice and keep a 16-bit inverse map."""
from pathlib import Path
import subprocess

s=Path('peer14.hip').read_text()
s=s.replace('struct alignas(16) Route { int e[8]; };',
            'struct alignas(16) Route { short e[8]; };')
s=s.replace('Route route[R*T];','unsigned long long route[R*T];')
s=s.replace('struct Mail {','static_assert(R*T*16 <= 32768);\nstruct Mail {')
a=s.index('    for(int i=t;i<T*8;')
b=s.index('    return;',a)
s=s[:a]+'''    if(t<T){
        unsigned long long packed=0;
        if(t<rows){
            #pragma unroll
            for(int k=0;k<8;++k){
                int e=(int)ids[t*8+k]-int(blockIdx.x)*16;
                if(unsigned(e)<16) packed|=(unsigned long long)(e+1)<<(8*k);
            }
        }
        peers.p[blockIdx.x]->route[rank*T+t]=packed;
    }
'''+s[b:]
s=s.replace('int e=me->route[r].e[i]-rank*16;',
            'int e=int((me->route[r]>>(8*i))&255)-1;')
assert 'me->route[r].e' not in s
Path('peer18.hip').write_text(s)
for name in ('peer14.py','check_peer14.py','route14.py'):
    src=Path(name).read_text().replace('peer14','peer18').replace('route14','route18')
    if name=='route14.py':
        src=src.replace('peer12','peer14').replace('m in (24,36)','m in (30,33)')
    if name=='peer14.py':
        src=src.replace('pos=x.new_empty((16*72,8),dtype=torch.int32)',
                        'pos=x.new_empty((16*72,8),dtype=torch.int16)')
        assert 'dtype=torch.int16' in src
    dest=Path(name.replace('14','18'))
    compile(src,str(dest),'exec')
    dest.write_text(src)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer18.hip -o libpeer18.so'.split(),check=True)
