"""Read the projection weights once for the 72 target rows. Keep draft tiles."""
from pathlib import Path
import shutil
proof,=(l for l in Path('logs/head72.log').read_text().splitlines()
        if l.startswith('verified 72 (128, 128, 128, 4, 1) '))
assert float(proof.split()[-1])<.98
root=Path('vocab72')
shutil.copytree('ahead72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'vllm/model_executor/layers/hy4_head.py'
assert not p.is_symlink()
s=p.read_text()
a='    y = project(a, w, 16 if m <= 16 else 64, 64, 128, 2, 1)'
assert s.count(a)==1
s=s.replace(a,'''    if m == 72:
        y = project(a, w, 128, 128, 128, 4, 1)
    else:
    '''+a)
s=s.replace('print("HY4 lm44 verified", m, flush=True)','print("HY4 vocab128 verified" if m == 72 else "HY4 lm44 verified", m, flush=True)')
compile(s,str(p),'exec')
p.write_text(s)
