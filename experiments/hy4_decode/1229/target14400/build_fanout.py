"""Compare four and sixteen wavefronts for publishing EP16 completion."""
from pathlib import Path
import subprocess

for version,width in ((41,4),(42,1)):
    s=Path('peer36.hip').read_text()
    i=s.index('    int j=threadIdx.x;',s.index('void notify_all'))
    j=s.index('\n}',i)
    s=s[:i]+f'''    constexpr int width={width};
    int wave=threadIdx.x/64,lane=threadIdx.x%64;
    Mail* me=peers.p[rank];
    const volatile unsigned int* epoch=&me->step;
    unsigned int step=*epoch+1;
    __syncthreads();
    if(lane<width){{
        int dst=(rank+wave*width+lane)%R;
        volatile unsigned int* send=peers.p[dst]->signals;
        send[rank]=step;
        __threadfence_system();
    }}
    if(!threadIdx.x) me->step=step;'''+s[j:]
    assert s.count('notify_all<<<1,64,')==2
    s=s.replace('notify_all<<<1,64,',f'notify_all<<<1,{1024//width},')
    Path(f'peer{version}.hip').write_text(s)
    for stem in ('peer','check_peer'):
        s=Path(stem+'36.py').read_text().replace('peer36',f'peer{version}')
        Path(f'{stem}{version}.py').write_text(s)
    subprocess.run(f'hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer{version}.hip -o libpeer{version}.so'.split(),check=True)
s=Path('route_split_send.py').read_text().replace('peer37','peer41').replace('peer38','peer42').replace('peer36/37/38','peer36/41/42').replace('route_split_send','route_fanout')
Path('route_fanout.py').write_text(s)
