"""Use a verified EP16 implementation only when recorded 30-row traffic improves."""
from pathlib import Path
import json
import sys
import shutil

src,dst,num=sys.argv[1:]
assert num in ('16','17','18')
assert src in ('prefetch60','rotary60','reserve60') and Path(dst).name==dst
check=Path('logs/check_peer'+num+'.log').read_text().splitlines()
assert any(x.startswith('verified EP16') for x in check)
assert sum('errors [0, 0, 0]' in x for x in check)==8
prefix=f'verified 16 ranks, 154 layers, native/peer14/peer{num} ms '
line,=(x for x in Path('logs/route'+num+'.log').read_text().splitlines() if x.startswith(prefix))
times=json.loads(line[len(prefix):])
assert times[0][2]<min(times[0][:2])*.99,times
print(num,times)
if dst.endswith('66'):
    assert times[1][2]<min(times[1][:2])*.99,times
base=Path(src)/'hcu_vllm_das'
def transport(n):
    return Path('peer'+n+'.py').read_text().replace('class PeerGroup:', 'class PeerGroup:\n    active = False')
assert (base/'peer6.py').read_text()==transport('14')
assert (base/'hy4_ll_experts.py').read_text().count('peer14 enabled')==1
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
pkg=Path(dst)/'hcu_vllm_das'
for path,new in [(pkg/'peer6.py',transport(num)),(pkg/'hy4_ll_experts.py',
    (base/'hy4_ll_experts.py').read_text().replace('peer14 enabled','peer'+num+' enabled'))]:
    if dst.endswith('66') and path.name=='hy4_ll_experts.py':
        assert new.count('if capacity in (48,54,60):')==1
        new=new.replace('if capacity in (48,54,60):','if capacity == 66:')
    assert not path.is_symlink()
    compile(new,str(path),'exec')
    path.write_text(new)
