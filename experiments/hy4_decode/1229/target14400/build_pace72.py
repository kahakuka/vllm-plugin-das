"""Retain jointmm72's EP20 exchange, add text staging and verified 36-row iHC."""
from pathlib import Path
import shutil
root=Path('pace72')
shutil.copytree('jointmm72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
for parent,name in [('rapid72','models/hy4_standard/d576_model_state.py'),('blend72','hy4_ihc_launch.py')]:
    f=Path('hcu_vllm_das')/name
    assert not (root/f).is_symlink()
    shutil.copyfile(Path(parent)/f,root/f)
assert (root/'hcu_vllm_das/ihc_prefetch.py').read_bytes()==Path('ihc_prefetch.py').read_bytes()
assert 'libpeer20.so' in (root/'hcu_vllm_das/peer6.py').read_text()
