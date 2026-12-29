"""Decrease the number of waves spent on idle mailbox entries."""
from pathlib import Path
import subprocess
s=Path('peer5.hip').read_text()
a=s.index('__global__ void unpack')
b=s.index('__global__ void reduce')
s=s[:a]+s[a:b].replace('j<3','j<6').replace('256*j','128*j')+s[b:].replace('R*T,256','R*T,128')
assert s.count('R*T,128')==2
Path('peer6.hip').write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer6.hip -o libpeer6.so'.split(),check=True)
Path('peer6.py').write_text(Path('peer5.py').read_text().replace('libpeer5','libpeer6'))
Path('check_peer6.py').write_text(Path('check_peer5.py').read_text().replace('peer5','peer6'))
