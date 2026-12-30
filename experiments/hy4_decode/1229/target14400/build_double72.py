"""Test two groups of EP16 destinations per row on the validated slots overlay."""
from pathlib import Path
import shutil
root=Path('double72')
shutil.copytree('slots72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/peer6.py'
assert not p.is_symlink() and p.read_text().count('libpeer36.so')==1
p.write_text(p.read_text().replace('libpeer36.so','libpeer37.so'))
