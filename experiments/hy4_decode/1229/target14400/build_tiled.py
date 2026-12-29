"""Combine selected D576 traversal and validated HIPC and hipBLASLt choices."""
from pathlib import Path
from difflib import unified_diff
import json
import shutil

assert json.loads(Path('reuse72.json').read_text())==[4,False,2,False]
assert json.loads(Path('hipc48in72.json').read_text())==[dict(MODE=1322,PERSISTENT_MULTIPLIER=i) for i in (8,6)]
for p in Path('lt_wide').rglob('*.plan'):
    assert p.read_bytes()==(Path('lt72')/p.relative_to('lt_wide')).read_bytes()
plans={p.stem for p in Path('lt72').rglob('*.plan') if not (Path('lt_wide')/p.relative_to('lt72')).exists()}
assert plans=={'_'.join(l.split()[:3]) for l in Path('logs/tune_lt72.log').read_text().splitlines() if l.endswith('True True')}
dst=Path('tiled72')
shutil.copytree('hybrid72',dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
patch=[]
def edit(name,pairs):
    path=dst/name
    src=out=path.read_text()
    for before,after in pairs:
        assert out.count(before)==1
        out=out.replace(before,after)
    compile(out,name,'exec')
    path.write_text(out)
    patch.extend(unified_diff(src.splitlines(True),out.splitlines(True),'a/'+name,'b/'+name,n=0))

edit('hcu_vllm_das/block_mla.py',[
    ('REUSE:tl.constexpr):','REUSE:tl.constexpr, FORWARD:tl.constexpr):'),
    ('idx=512//D-1-i','idx=i if FORWARD else 512//D-1-i'),
    ('value=keys[512//D-1-i]','value=keys[i] if FORWARD else keys[512//D-1-i]'),
    ('counts,n,d,reuse,num_warps','counts,n,d,reuse,rows==72 and d==128,num_warps')])
edit('hcu_vllm_das/hy4_ll_experts.py',[
    ('hint == 16 and out.shape[:2] == (16, 768)','hint == 16 and out.shape[:2] in ((16, 768), (16, 1152))'),
    ('HIPC48 active {shape}', 'HIPC16 active {out.shape[:2]} {shape}')])
edit('hcu_adapter/kernels/int8_scaled_mm_cpp.py',[("parents[3]/'lt_wide'","parents[3]/'lt72'")])
Path('tiled72.patch').write_text(''.join(patch))
