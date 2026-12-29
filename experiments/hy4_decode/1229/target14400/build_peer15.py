"""Read all eight IPC payloads before the ordered FP32 accumulation."""
from pathlib import Path
import subprocess

s=Path('peer12.hip').read_text()
a=s.index('    float acc[8]')
b=s.index('    Vec result;',a)
s=s[:a]+'''    // Slots are initialized by allocate(). A negative route has no writer.
    Vec values[8];
    #pragma unroll
    for(int k=0;k<8;k++) values[k]=me->received[r*8+k][i];
    float acc[8]={};
    #pragma unroll
    for(int k=0;k<8;k++){
        int index=r*8+k;
        if(ids[index]>=0){
            #pragma unroll
            for(int j=0;j<8;j++) acc[j]=fmaf(float(values[k].x[j]),w[index],acc[j]);
        }
    }
'''+s[b:]
Path('peer15.hip').write_text(s)
for name in ('peer14.py','check_peer14.py','route14.py'):
    src=Path(name).read_text().replace('peer14','peer15').replace('route14','route15')
    dest=Path(name.replace('14','15'))
    compile(src,str(dest),'exec')
    dest.write_text(src)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer15.hip -o libpeer15.so'.split(),check=True)
