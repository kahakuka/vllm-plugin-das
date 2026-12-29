"""Use two wavefronts for one peer return with the same slot order and destinations."""
from pathlib import Path
import subprocess

s=Path('peer14.hip').read_text()
a=s.index('__global__ void combine(')
b=s.index('__global__ void reduce(',a)
body=s[a:b].replace('i<8?pos[r].e[i]', '(i%64)<8?pos[r].e[i%64]').replace('j<12;j++','j<6;j++').replace('64*j+i','128*j+i')
assert 'j<6;' in body and body.count('128*j+i')==2
s=(s[:a]+body+s[b:]).replace('combine<<<R*T,64','combine<<<R*T,128')
assert 'combine<<<R*T,128' in s
Path('peer16.hip').write_text(s)
for name in ('peer14.py','check_peer14.py','route14.py'):
    src=Path(name).read_text().replace('peer14','peer16').replace('route14','route16')
    if name=='route14.py':
        src=src.replace('peer12','peer14').replace('m in (24,36)','m in (30,33)')
    dest=Path(name.replace('14','16'))
    compile(src,str(dest),'exec')
    dest.write_text(src)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer16.hip -o libpeer16.so'.split(),check=True)
