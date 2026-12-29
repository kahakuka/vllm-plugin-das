"""Enable the measured 25 MHz watchdog on the validated early notification path."""
from pathlib import Path
import shutil
import sys

size, = sys.argv[1:]
assert size in ('60', '66')
checks = Path('logs/check_peer20.log').read_text().splitlines()
assert 'verified EP16' in checks and sum('errors [0, 0, 0]' in s for s in checks)==8
assert sum(s.startswith('timer MHz ') and 24<float(s.split()[3])<26 for s in checks)==16
assert any(s.startswith('verified 16 ranks') for s in Path('logs/route20.log').read_text().splitlines())
root = Path('stable'+size)
shutil.copytree('notify'+size,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/peer6.py'
assert not p.is_symlink()
s=p.read_text().replace('libpeer19','libpeer20')
assert "libpeer20.so" in s and "def check_join(self)" in s and "libpeer19" not in s
p.write_text(s)
