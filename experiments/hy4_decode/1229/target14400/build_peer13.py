"""Quantize once and multicast the resident payload to the unique targets of a token."""
from pathlib import Path
import subprocess

s=Path('peer12.hip').read_text()
a=s.index('    alignas(16) Code local')
b=s.index('};',a)
s=s[:a]+s[b:]
a=s.index('__global__ void routes')
b=s.index('// Each block owns',a)
f=Path('peer10.hip').read_text()
kernel=f[f.index('__global__ void dispatch'):f.index('    int r=(blockIdx.x-R)')]
kernel+='''    int r=blockIdx.x-R;
    int off=rank*T+r;
    unsigned mask=0;
    #pragma unroll
    for(int k=0;k<8;k++){
        int target=(int)ids[r*8+k]>>4;
        if(target>=0 && target<R) mask|=1u<<target;
    }
    if(!mask) return;
'''
kernel+=f[f.index('    Vec data[3]'):f.index('        peer->payload[off]')]
kernel=kernel.replace('        peer->scale[off]=scale;\n','').replace(
    '    __syncthreads();','    __syncthreads();\n    Code packet[3];')
kernel+='''        packet[j]=q;
    }
    while(mask){
        Mail* peer=peers.p[__ffs(mask)-1];
        if(!i) peer->scale[off]=scale;
        #pragma unroll
        for(int j=0;j<3;j++) peer->payload[off][j*256+i]=packet[j];
        mask&=mask-1;
    }
}

'''
s=s[:a]+kernel+s[b:]
a=s.index('    dispatch<<<')
b=s.index('    return hipGetLastError();',a)
s=s[:a]+'    dispatch<<<R+rows,256,0,stream>>>(*peers,rank,rows,x,ids,counts);\n'+s[b:]
Path('peer13.hip').write_text(s)
for f in ('peer12.py','check_peer12.py','route12.py'):
    Path(f.replace('12','13')).write_text(Path(f).read_text().replace('peer12','peer13').replace('route12.py','route13.py'))
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer13.hip -o libpeer13.so'.split(),check=True)
