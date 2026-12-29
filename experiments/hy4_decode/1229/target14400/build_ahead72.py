"""Use the measured 36-row iHC prefetch without changing 24/27/30/33 launches."""
from pathlib import Path
import shutil
log=Path('logs/ihc_prefetch36.log').read_text().splitlines()
assert 'done' in log and len([x for x in log if x.startswith('reference us')])==5
line,=(x for x in log if x.startswith('verified (12, 2, 3, False)'))
assert float(line.split()[-1])<.98
root=Path('ahead72')
shutil.copytree('jointmm72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/hy4_ihc_launch.py'
assert not p.is_symlink() and (p.parent/'ihc_prefetch.py').read_bytes()==Path('ihc_prefetch.py').read_bytes()
s=p.read_text()
for a,b in [('if rows in (27, 30, 33):','if rows in (27, 30, 33, 36):'),
            ('*args, token_first=False','*args, token_first=rows==36'),
            ('group=2 if rows==30 else 1','group=2 if rows in (30,36) else 1'),
            ('x,*args,token_first=rows==36,warps=4,stride=12,group=2 if rows in (30,36) else 1','x,*args,token_first=False,warps=4,stride=12,group=1')]:
    assert s.count(a)==1,a
    s=s.replace(a,b)
compile(s,str(p),'exec')
p.write_text(s)
