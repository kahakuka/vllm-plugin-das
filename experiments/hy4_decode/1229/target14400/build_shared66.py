"""Extend the exact Q path with measured 30/33-row shared-expert down projections."""
from pathlib import Path
import ast
import subprocess
import sys

src,name=sys.argv[1:]
assert (src,name) in [('wide12','qwide66'),('join60','full60'),('stride60','pipe60')]
updates={(30,6144,2048):(32,64,128,2,2,16,2),
         (33,6144,2048):(64,32,128,2,2,16,2)}
rows=Path('logs/shared_6144_2048.log').read_text().splitlines()
assert 'complete 6144 2048' in rows
for (m,n,k),cfg in updates.items():
    line,=(s for s in rows if s.startswith(f'verified {m} {n} {k} {cfg} '))
    avg,worst=map(float,line.split()[-2:])
    assert avg<.95 and worst<.98
subprocess.run([sys.executable,'build_qpaths.py',src,name],check=True)
p=Path(name)/'hcu_adapter/kernels/int8_scaled_mm_cpp.py'
s=p.read_text()
line,=(v for v in s.splitlines() if v.startswith('_q_plans='))
plans=ast.literal_eval(line.split('=',1)[1])
assert not plans.keys() & updates.keys()
if name in ('full60','pipe60'):
    cfg=(64,64,128,2,2,16,2)
    test=Path('logs/split_8192_2048.log').read_text().splitlines()
    assert 'complete 8192 2048' in test
    hit,=(v for v in test if v.startswith(f'verified 54 8192 2048 {cfg} '))
    assert max(map(float,hit.split()[-2:]))<.8
    updates[54,8192,2048]=cfg
    import shutil
    shutil.copy2('proj_split.py',p.with_name('proj_split.py'))
    assert s.count('            from .proj_tile import run')==2
    s=s.replace('            from .proj_tile import run',
                '            if (m,n,k)==(54,8192,2048):\n                from .proj_split import run\n            else:\n                from .proj_tile import run')
s=s.replace(line,'_q_plans='+repr({**plans,**updates}))
s=s.replace('HY4 Q projection','HY4 INT8 projection')
compile(s,str(p),'exec')
p.write_text(s)
