"""Fuse quantization and peer stores for each distinct destination of one token."""
from pathlib import Path
import subprocess

s=Path('peer6.hip').read_text().replace('    Code local[T][V];\n    float local_scale[T];\n','')
a=s.index('__global__ void routes(')
b=s.index('    Vec data[3];',a)
s=s[:a]+'''__global__ void dispatch(Peers peers,int rank,int rows,const Vec* x,const long* ids,int* counts){
    int i=threadIdx.x;
    if(blockIdx.x<R){
        if(blockIdx.x==0 && i<R) counts[i]=0;
        for(int n=i;n<T*8;n+=blockDim.x){
            peers.p[blockIdx.x]->route[rank*T+n/8].e[n%8]=n<rows*8?(int)ids[n]:-1;
        }
        return;
    }
    int r=(blockIdx.x-R)/8,k=(blockIdx.x-R)%8;
    int target=(int)ids[r*8+k]>>4;
    if(target<0 || target>=R) return;
    for(int j=0;j<k;j++) if(((int)ids[r*8+j]>>4)==target) return;
    Mail* peer=peers.p[target];
    int off=rank*T+r;
'''+s[b:]
s=s.replace('peers.p[rank]->local_scale[r]','peer->scale[off]').replace('peers.p[rank]->local[r]','peer->payload[off]')
a=s.index('    dispatch<<<')
b=s.index('    return hipGetLastError();',a)
s=s[:a]+'    dispatch<<<R+rows*8,256,0,stream>>>(*peers,rank,rows,x,ids,counts);\n'+s[b:]
Path('peer10.hip').write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer10.hip -o libpeer10.so'.split(),check=True)
for fn in ('peer7.py','check_peer7.py','route7.py'):
    target=fn.replace('7','10')
    Path(target).write_text(Path(fn).read_text().replace('peer7','peer10').replace('route7.py','route10.py'))
