"""Admit only measured Q projection shapes and require a native comparison before capture."""
from pathlib import Path
import shutil
import sys

src,name=sys.argv[1:]
assert src in ('join60','join66','wide9','wide12','stride60')
root=Path(name)
assert root.name==name and not root.exists()
plans={(60,8192,2048):(64,64,64,4,2,16,2),
       (60,4096,2048):(64,64,128,4,2,16,2),
       (66,4096,2048):(32,128,128,4,2,16,2)}
for (m,n,k),cfg in plans.items():
    rows=Path(f'logs/qb_{n}_{k}.log').read_text().splitlines()
    assert f'complete {n} {k}' in rows
    line,=(s for s in rows if s.startswith(f'verified {m} {n} {k} {cfg} '))
    assert max(map(float,line.split()[-2:]))<.75
shutil.copytree(src,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
path=root/'hcu_adapter/kernels/int8_scaled_mm_cpp.py'
assert not path.is_symlink()
shutil.copy2('proj_tile.py',path.with_name('proj_tile.py'))
s=path.read_text()
a='def try_scaled_mm(a,w,sa,sw,*,tune=False):'
b='        # Capture must never compile a library or create a plan directory.'
c='        return out if result else None'
assert all(s.count(line)==1 for line in (a,b,c))
s=s.replace(a,'_q_plans='+repr(plans)+'\n_q_verified=set()\n\n'+a)
s=s.replace(b,'''        plan=None if tune else _q_plans.get((m,n,k))
        key=(a.device,m,n,k)
        if plan and key in _q_verified:
            from .proj_tile import run
            return run(a,w,sa,sw,*plan)
'''+b)
s=s.replace(c,'''        if result and plan and not capturing:
            from .proj_tile import run
            from vllm.logger import init_logger
            candidate=run(a,w,sa,sw,*plan)
            if not candidate.equal(out):
                raise RuntimeError(f'HY4 Q projection mismatch {key}')
            _q_verified.add(key)
            init_logger('vllm.hy4.proj').info_once(f'HY4 Q projection verified {key}')
'''+c)
compile(s,str(path),'exec')
path.write_text(s)
