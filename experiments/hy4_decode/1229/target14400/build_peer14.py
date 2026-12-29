"""Interleave combine writes across destination ranks in each group of 16 waves."""
from pathlib import Path
import subprocess

s=Path('peer12.hip').read_text()
a=s.index('__global__ void combine(')
b=s.index('    int idx=',a)
assert 'int r=blockIdx.x,i=threadIdx.x;' in s[a:b]
s=s[:a]+s[a:b].replace('int r=blockIdx.x,i=threadIdx.x;',
    'int r=(blockIdx.x%R)*T+blockIdx.x/R,i=threadIdx.x;')+s[b:]
assert sorted((i%16)*72+i//16 for i in range(72*16))==list(range(72*16))
Path('peer14.hip').write_text(s)
for p in ('peer12.py','check_peer12.py','route12.py'):
    src=Path(p).read_text().replace('peer12','peer14').replace('route12','route14')
    if p=='route12.py':
        src=src.replace('peer6','peer12')
    out=Path(p.replace('12','14'))
    compile(src,str(out),'exec')
    out.write_text(src)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer14.hip -o libpeer14.so'.split(),check=True)
