"""Combine verified EP16 single-pass sends, the 72-row head and device positions."""
from pathlib import Path
import ast
import shutil
root=Path('swift72')
proof,=(s for s in Path('logs/route25.log').read_text().splitlines() if s.startswith('verified 16 ranks, 231 layers, native/peer20/peer21/peer25 ms '))
cost=ast.literal_eval(proof.split(' ms ')[1])[2]
assert cost[3] < min(cost[:3])
assert 'verified EP16' in Path('logs/check_peer25.log').read_text()
assert 'verified 609 prompts' in Path('logs/check_text72.log').read_text()
assert 'prompts 609 fragments 656502' in Path('logs/check_stream72.log').read_text()
assert 'verified 72 (128, 128, 128, 4, 1)' in Path('logs/head72.log').read_text()
shutil.copytree('rapid72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/peer6.py'
s=p.read_text()
assert s.count('libpeer21.so')==1 and not p.is_symlink()
p.write_text(s.replace('libpeer21.so','libpeer25.so'))
head=Path('vllm/model_executor/layers/hy4_head.py')
assert not (root/head).is_symlink()
shutil.copyfile(Path('vocab72')/head,root/head)
