"""Use 128-bit peer writes and avoid expanding inactive rows into all eight return branches."""
from pathlib import Path
import subprocess

s=Path('peer6.hip').read_text()
s=s.replace('struct Route {','struct alignas(16) Route {')
s=s.replace('    Code payload','    alignas(16) Code payload').replace('    Code local','    alignas(16) Code local')
a='        #pragma unroll\n        for(int j=0;j<6;j++) peer->payload[off][128*j+t]=peers.p[rank]->local[row][128*j+t];'
assert s.count(a)==1
s=s.replace(a,'''        const auto* src=reinterpret_cast<const uint4*>(peers.p[rank]->local[row]);
        auto* dst=reinterpret_cast<uint4*>(peer->payload[off]);
        #pragma unroll
        for(int j=0;j<3;j++) dst[128*j+t]=src[128*j+t];''')
a=s.index('    __shared__ int dst[8];')
b=s.index('__global__ void combine',a)
c=s.index('__global__ void reduce',b)
s=s[:a]+'''    int idx=-1;
    if(i<8){
        int e=me->route[r].e[i]-rank*16;
        if(e>=0 && e<16){
            idx=e*cap+atomicAdd(counts+e,1);
            scale[idx]=me->scale[r];
        }
        pos[r].e[i]=idx;
    }
    unsigned mask=(unsigned)__ballot(idx>=0);
    if(!mask) return;
    const auto* src=reinterpret_cast<const uint4*>(me->payload[r]);
    uint4 packet[6];
    #pragma unroll
    for(int j=0;j<6;j++) packet[j]=src[64*j+i];
    while(mask){
        int k=__ffs(mask)-1;
        int slot=__shfl(idx,k,64);
        auto* dst=reinterpret_cast<uint4*>(q+slot*V);
        #pragma unroll
        for(int j=0;j<6;j++) dst[64*j+i]=packet[j];
        mask&=mask-1;
    }
    return;
}
'''+s[b:s.index('    Route p=pos[r];',b)]+'''    int idx=i<8?pos[r].e[i]:-1;
    unsigned mask=(unsigned)__ballot(idx>=0);
    while(mask){
        int k=__ffs(mask)-1;
        int slot=__shfl(idx,k,64);
        auto* dst=peers.p[r/T]->received[(r%T)*8+k];
        #pragma unroll
        for(int j=0;j<12;j++) dst[64*j+i]=y[slot*V+64*j+i];
        mask&=mask-1;
    }
    return;
}
'''+s[c:].replace('R*T,128','R*T,64')
assert s.count('R*T,64')==2
Path('peer9.hip').write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer9.hip -o libpeer9.so'.split(),check=True)
for fn in ('peer7.py','check_peer7.py','route7.py'):
    target=fn.replace('7','9')
    Path(target).write_text(Path(fn).read_text().replace('peer7','peer9').replace('route7.py','route9.py'))
