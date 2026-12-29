"""Use a validated transport in a copy of the joined EP service."""
import json
from pathlib import Path
import shutil
import sys

src,name,num=sys.argv[1:]
assert src in ('join60','joinpack60') and num in ('9','10','11','12','14')
dest=Path(name)
assert name==dest.name and not dest.exists()
tests=Path(f'logs/check_peer{num}.log').read_text().splitlines()
assert 'verified EP16' in tests and sum('errors [0, 0, 0]' in l for l in tests)==8
base_num=12 if num=='14' else 6
prefix=f'verified 16 ranks, 154 layers, native/peer{base_num}/peer{num} ms '
line,=(s for s in Path(f'logs/route{num}.log').read_text().splitlines() if s.startswith(prefix))
rows=json.loads(line[len(prefix):])
assert len(rows)==2 and all(c<native for native,base,c in rows)
if num!='11':
    assert sum(r[2] for r in rows)<sum(r[1] for r in rows)
shutil.copytree(src,dest,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
pkg=dest/'hcu_vllm_das'
path=pkg/'peer6.py'
assert path.is_file() and not path.is_symlink()
s=Path(f'peer{num}.py').read_text()
assert s.count('class PeerGroup:')==1
s=s.replace('class PeerGroup:', 'class PeerGroup:\n    active = False')
compile(s,str(path),'exec')
path.write_text(s)
path=pkg/'hy4_ll_experts.py'
s=path.read_text()
assert not path.is_symlink() and s.count('if capacity in (48,54,60):')==1
if num in ('11','12'):
    s=s.replace('if capacity in (48,54,60):','if capacity == 66:')
s=s.replace('HY4 EP16 IPC enabled',f'HY4 EP16 IPC peer{num} enabled')
compile(s,str(path),'exec')
path.write_text(s)
