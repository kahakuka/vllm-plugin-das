"""Use EP16 peer32 only after DeepEP and measured route validation."""
from pathlib import Path
import ast
import shutil
from statistics import median
root=Path('return72')
assert 'verified EP16' in Path('logs/check_peer32.log').read_text()
proof,=(l for l in Path('logs/route32.log').read_text().splitlines() if l.startswith('verified 16 ranks, 77 layers, peer21/25/28/32 ms '))
times,=ast.literal_eval(proof.split(' ms ')[1])
assert times[-1]<min(times[:-1])
assert 'prompts 609 fragments 656502' in Path('logs/check_stream72.log').read_text()
rows=[s.split() for s in Path('logs/probe_row72.log').read_text().splitlines() if s.startswith('exact ')]
assert len(rows)==40 and {(int(r[1]), int(r[2])) for r in rows}=={(gpu,m) for gpu in range(0,16,2) for m in (24,27,30,33,36)}
base,trial=(median(float(r[i]) for r in rows if r[2]=='36') for i in (3,4))
print('36 rows old/new',base,trial)
shutil.copytree('rapid72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/peer6.py'
s=p.read_text()
assert s.count('libpeer21.so')==1 and not p.is_symlink()
p.write_text(s.replace('libpeer21.so','libpeer32.so'))
if trial<base*.98:
    p=root/'hcu_vllm_das/tp_quant.py'
    assert p.read_bytes()==Path('tp_quant.py').read_bytes() and not p.is_symlink()
    shutil.copyfile('tp_row.py',p)
    print('per-row exchange enabled')
