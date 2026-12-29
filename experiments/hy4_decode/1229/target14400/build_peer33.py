"""Signal each destination when its last combine block has completed."""
from pathlib import Path
import subprocess

s=Path('peer32.hip').read_text().replace('signals[R], step;', 'signals[R], step, returned[R], finished[R];')
a=s.index('__device__ void wait_for')
b=s.index('__global__ void send',a)
s=s[:b]+s[a:b].replace('wait_for','wait_return').replace('me->signals','me->returned')+s[b:]
tag='\n}\n__global__ void reduce'
assert s.count(tag)==1
s=s.replace(tag,'''
    __threadfence_system();
    __syncthreads();
    if(!i){
        Mail* me=peers.p[rank];
        if(atomicInc(me->finished+src,T/2-1)==T/2-1){
            __threadfence_system();
            ((volatile Mail*)peers.p[src])->returned[rank]=me->step;
        }
    }'''+tag)
s=s.replace('if(threadIdx.x<R) wait_for(me,threadIdx.x);','if(threadIdx.x<R) wait_return(me,threadIdx.x);')
s=s.replace('rank,y,pos);\n    notify_all<<<1,64,0,stream>>>(*peers,rank);','rank,y,pos);')
assert s.count('notify_all<<<')==1
Path('peer33.hip').write_text(s)
for name in ('peer32.py','check_peer32.py'):
    Path(name.replace('32','33')).write_text(Path(name).read_text().replace('peer32','peer33'))
p=Path('route32.py').read_text().replace('peer21,peer25,peer28,peer32','peer32,peer33')
p=p.replace('peer21.PeerGroup(group),peer25.PeerGroup(group),peer28.PeerGroup(group),peer32.PeerGroup(group)','peer32.PeerGroup(group),peer33.PeerGroup(group)')
Path('route33.py').write_text(p.replace('peer21/25/28/32','peer32/33').replace('route32.py','route33.py'))
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer33.hip -o libpeer33.so'.split(),check=True)
