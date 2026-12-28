"""Create isolated W4A8 scheduling trials from the D-only baseline."""
import difflib
import shutil
import sys
from pathlib import Path

floor, grid=map(int,sys.argv[1:])
assert floor in [16,32,64] and grid in [16,32,64,128]
root=Path(f'm{floor}_p{grid}')
shutil.copytree('overlay',root,ignore=shutil.ignore_patterns('__pycache__'))
patch=[]
def change(file, changes):
    path=root/'hcu_vllm_das'/file
    old=s=path.read_text()
    for before,after in changes:
        assert s.count(before)==1, before
        s=s.replace(before,after)
    compile(s,str(path),'exec')
    path.write_text(s)
    name='hcu_vllm_das/'+file
    patch.extend(difflib.unified_diff(old.splitlines(True),s.splitlines(True),'a/'+name,'b/'+name))

change('hy4_ll_experts.py', [
    ('max(64, estimate)',f'max({floor}, estimate)'),
    ('expected-M floor64',f'expected-M floor{floor}'),
    ('activation persistent128',f'activation persistent{grid}')])
change('moe/hy4_native_activation.py', [
    ('PARALLEL: tl.constexpr = 128', f'PARALLEL: tl.constexpr = {grid}'),
    ('(experts, 128)',f'(experts, {grid})')])
root.with_suffix('.patch').write_text(''.join(patch))
