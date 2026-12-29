"""Enable the tested 72-row plans for the 96-request D-only trial."""
from pathlib import Path
import shutil

def log(name):
    return Path('logs/'+name+'.log').read_text()
assert 'verified EP16' in log('peer16cap72')
assert log('peer16cap72').count('errors [0, 0, 0]')==8
assert 'gate verified 72 [4, 8, 16]' in log('tune_gate72')
assert 'complete index rotation' in log('index72')
assert 'complete strided rotary' in log('rotate72')
def best(name,prefix):
    candidates=[s.split() for s in log(name).splitlines() if s.startswith(prefix)]
    time,group=min((float(x[-1]),int(x[-3])) for x in candidates if float(x[-1])<float(x[-2]))
    print(prefix,group,time)
    return group
index=best('index72','verified 72 ')
g0=best('rotate72','verified False 72 ')
g1=best('rotate72','verified True 72 ')
dst=Path('focus72')
shutil.copytree('focus66',dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
def edit(name,*changes):
    p=dst/name
    assert not p.is_symlink()
    s=p.read_text()
    for a,b in changes:
        assert s.count(a)==1,(name,a)
        s=s.replace(a,b)
    if p.suffix=='.py':compile(s,str(p),'exec')
    p.write_text(s)
edit('hcu_adapter/kernels/int8_scaled_mm_cpp.cpp',('capturing && m!=66','capturing && m!=72'),('reserve=((m==66)','reserve=((m==72)'))
edit('hcu_adapter/kernels/int8_scaled_mm_cpp.py',('capturing and m in (54, 60, 66)','capturing and m in (60, 66, 72)'))
edit('hcu_vllm_das/hy4_ll_experts.py',('if capacity == 66:', 'if capacity == 72:'))
edit('hcu_vllm_das/models/hy4_standard/attention.py',
     ('group = {60: 4,',f'group = {{72: {index}, 60: 4,'),
     ('group = {(48, False):',f'group = {{(72, False): {g0}, (72, True): {g1}, (48, False):'),
     ('attn_out.shape[0] in (48, 54, 60, 66)','attn_out.shape[0] in (48, 54, 60, 66, 72)'))
