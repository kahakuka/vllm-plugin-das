"""Widen the verified EP16 mailbox for uniform 11-way speculative decode."""
from pathlib import Path
import subprocess

def make(src,dst,*changes):
    s=Path(src).read_text()
    for a,b in changes:
        assert s.count(a)>=1,a
        s=s.replace(a,b)
    Path(dst).write_text(s)

make('peer6.hip','peer11.hip',('T=64','T=72'))
make('peer6.py','peer11.py',('libpeer6','libpeer11'),('min(cap,64)','min(cap,72)'),('16*64,8','16*72,8'))
make('check_peer7.py','check_peer11.py',('peer7','peer11'),('cap=60','cap=66'),('(60,0.)','(66,0.)'),('run(60,','run(66,'))
make('route7.py','route11.py',('peer7','peer11'),('route7.py','route11.py'),('cap=60','cap=66'),('run(60,','run(66,'))
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer11.hip -o libpeer11.so'.split(),check=True)
