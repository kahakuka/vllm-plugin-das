"""Keep two graph banks for the steady decode size under the KV budget."""
from pathlib import Path
import shutil
import sys
src,dst=sys.argv[1:]
assert src in ('banks60','banks66') and Path(dst).name==dst
m=int(src[-2:])
assert 'verified 480 retained graph segments' in Path('logs/check_banks.log').read_text()
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=Path(dst)/'hcu_adapter/kernels/int8_scaled_mm_cpp.cpp'
assert not p.is_symlink()
s=p.read_text()
for old,new in [
        ('max_capture_handles=640;', 'max_capture_handles=176;'),
        ('if(!capturing)prune_captures();',f'''// Reserve independent handles for the two graphs at the target size.
        if(capturing && m!={m})return 0;
        if(!capturing)prune_captures();'''),
        ('(m==54 || m==60 || m==66)', f'(m=={m})'),
        ('? 96 : capture_spares_per_stream;', '? 80 : capture_spares_per_stream;')]:
    assert s.count(old)==1
    s=s.replace(old,new)
p.write_text(s)
