"""Use the vectorized peer transport for the eleven-request decode graph."""
from pathlib import Path
import subprocess

for source,target,old,new in (
    ('peer9.hip','peer12.hip','T=64','T=72'),
    ('peer11.py','peer12.py','libpeer11','libpeer12'),
    ('check_peer11.py','check_peer12.py','peer11','peer12'),
    ('route11.py','route12.py','peer11','peer12'),
):
    s=Path(source).read_text()
    assert old in s
    Path(target).write_text(s.replace(old,new).replace('route11.py','route12.py'))
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer12.hip -o libpeer12.so'.split(),check=True)
