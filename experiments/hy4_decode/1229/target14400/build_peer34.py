"""Wait on the contributors of each output. Retain one global reuse barrier."""
from pathlib import Path
import subprocess

s=Path('peer32.hip').read_text()
a='    if(threadIdx.x<R) wait_for(me,threadIdx.x);'
assert s.count(a)==1
s=s.replace(a,'''    // This block protects the next scatter even for unused ranks.
    if(blockIdx.x==gridDim.x-1){
        if(threadIdx.x<R) wait_for(me,threadIdx.x);
        return;
    }
    if(threadIdx.x<8){
        long expert=ids[r*8+threadIdx.x];
        if(expert>=0) wait_for(me,int(expert)>>4);
    }''')
assert s.count('reduce<<<rows*3,')==1
s=s.replace('reduce<<<rows*3,','reduce<<<rows*3+1,')
Path('peer34.hip').write_text(s)
for name in ('peer32.py','check_peer32.py'):
    Path(name.replace('32','34')).write_text(Path(name).read_text().replace('peer32','peer34'))
p=Path('route33.py').read_text().replace('peer33','peer34').replace('peer32/33','peer32/34').replace('route33.py','route34.py')
Path('route34.py').write_text(p)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer34.hip -o libpeer34.so'.split(),check=True)
