"""Select the verified receiver with the lowest 36-row shared-expert replay latency."""
from pathlib import Path
import ast
import shutil
proof,=(l for l in Path('logs/route22.log').read_text().splitlines() if l.startswith('verified 16 ranks, 231 layers,'))
measured=ast.literal_eval(proof.split(' ms ')[1])[2]
assert min(measured)==measured[2] and measured[2]<measured[1]*.98
assert 'verified EP16' in Path('logs/check_peer21.log').read_text()
assert 'verified 16 ranks, 231 layers' in Path('logs/route21.log').read_text()
root=Path('short72')
shutil.copytree('vocab72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/peer6.py'
s=p.read_text()
assert s.count('libpeer20.so')==1 and not p.is_symlink()
s=s.replace('libpeer20.so','libpeer21.so')
compile(s,str(p),'exec')
p.write_text(s)
