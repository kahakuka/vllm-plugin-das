"""Extend exact MLA, masked GEMM and iHC plans through 11 requests per replica."""
from pathlib import Path
import json
import shutil
import sys

src,name=sys.argv[1:]
assert src in ('forward54','dual54')
root=Path(name)
assert root.name==name and not root.exists()
for m,opt in ((60,6),(66,8)):
    text=Path(f'logs/kq{m}.log').read_text().splitlines()
    test,=(s for s in text if s.startswith('(False, False, True, False, 2)'))
    assert test.endswith(' exact') and float(test.split()[-2])<.98
    plan=json.loads(Path(f'hipc{m}.json').read_text())
    assert plan==[{'MODE':1322,'PERSISTENT_MULTIPLIER':n} for n in (opt,6)]
    assert 'validated '+repr(plan) in Path(f'logs/tune{m}.log').read_text()
assert 'verified (False, 4, 12, 1)' in Path('logs/group33.log').read_text()
shutil.copytree(src,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))

def edit(file,*changes):
    path=root/'hcu_vllm_das'/file
    assert not path.is_symlink()
    text=path.read_text()
    for before,after in changes:
        assert text.count(before)==1
        text=text.replace(before,after)
    compile(text,str(path),'exec')
    path.write_text(text)

edit('block_mla.py',('rows in (48,54,72) and d==128','rows in (48,54,60,66,72) and d==128'))
edit('hy4_ihc_launch.py',('rows in (24,27,30,36)','rows in (24,27,30,33,36)'),
     ('group=2 if rows>=30 else 1','group=2 if rows in (30,36) else 1'))
edit('hy4_ll_experts.py',('((16, 768), (16, 864), (16, 1152))',
    '((16, 768), (16, 864), (16, 960), (16, 1056), (16, 1152))'),
    ('6 if shape == (6144, 2048) else 8','6 if out.shape[1]==960 or shape == (6144, 2048) else 8'))
