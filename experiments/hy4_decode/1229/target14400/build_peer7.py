"""Compact the receive/return passes to one wavefront per source token."""
from pathlib import Path
import subprocess

s=Path('peer6.hip').read_text()
a=s.index('    __shared__ int dst[8];')
b=s.index('__global__ void combine',a)
c=s.index('__global__ void reduce',b)
receive=s[a:b].replace('    __shared__ int dst[8];','    int idx=-1;').replace('        int idx=-1;\n','').replace('        dst[i]=idx;\n','')
receive=receive[:receive.index('    __syncthreads();')]+'''    #pragma unroll
    for(int k=0;k<8;k++){
        int slot=__shfl(idx,k,64);
        if(slot>=0){
            #pragma unroll
            for(int j=0;j<12;j++) q[slot*V+64*j+i]=me->payload[r][64*j+i];
        }
    }
    return;
}
'''
s=s[:a]+receive+s[b:c].replace('j<6','j<12').replace('128*j','64*j')+s[c:].replace('R*T,128','R*T,64')
assert s.count('R*T,64')==2
Path('peer7.hip').write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer7.hip -o libpeer7.so'.split(),check=True)
Path('peer7.py').write_text(Path('peer6.py').read_text().replace('libpeer6','libpeer7'))
s=Path('check_peer6.py').read_text().replace('peer6','peer7')
a=s.index('        a=data.cpu().numpy()')
b=s.index('    for left,right',a)
s=s[:a]+'''        ns=c.tolist()
        nmax=max(ns)
        a=data[:,:nmax].contiguous().cpu().numpy()
        b=scales[:,:nmax].contiguous().cpu().numpy()
        for e,n in enumerate(ns):
            yield sorted((a[e,i].tobytes(),b[e,i].tobytes()) for i in range(n))
'''+s[b:]
Path('check_peer7.py').write_text(s)
s=Path('route_test.py').read_text().replace('peer6','peer7').replace('peer5','peer6')
s=s.replace('from check_peer6 import compare','from check_peer7 import compare').replace('route_test.py','route7.py')
Path('route7.py').write_text(s)
