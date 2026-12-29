from pathlib import Path
from difflib import unified_diff
import shutil

for m in (48,54):
    rows = Path(f'logs/width{m}.log').read_text().splitlines()
    trial, = (l for l in rows if l.startswith("(128, 2, True, True, '')"))
    assert trial.endswith(" exact") and float(trial.split()[-2]) < .98
root = Path('forward54')
shutil.copytree('pair54',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
rel='hcu_vllm_das/block_mla.py'
p=root/rel
s=p.read_text()
assert not p.is_symlink() and s.count('rows==72 and d==128')==1
new=s.replace('rows==72 and d==128','rows in (48,54,72) and d==128')
compile(new,str(p),'exec')
p.write_text(new)
Path('forward54.patch').write_text(''.join(unified_diff(
    s.splitlines(True),new.splitlines(True),'a/'+rel,'b/'+rel,n=0)))
