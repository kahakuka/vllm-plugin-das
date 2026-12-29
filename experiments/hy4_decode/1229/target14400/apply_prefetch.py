"""Enable validated three-block iHC preloads for HY4 in a separate overlay."""
from pathlib import Path
import shutil
import sys
src,dst=sys.argv[1:]
assert src in ('rotary60','aux60','index60') and Path(dst).name==dst
for m in (27,30,33):
    lines=Path(f'logs/ihc_prefetch{m}.log').read_text().splitlines()
    assert 'done' in lines
    prefix=f'verified (12, {2 if m==30 else 1}, 3, False) '
    score,=(x[len(prefix):] for x in lines if x.startswith(prefix))
    med,worst=map(float,score.split())
    assert med < .97 and worst < 1.
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
pkg=Path(dst)/'hcu_vllm_das'
shutil.copy2('ihc_prefetch.py',pkg)
p=pkg/'hy4_ihc_launch.py'
assert not p.is_symlink()
s=p.read_text()
a='        from .ihc_group import triton_ihc_post_pre_rms_norm'
assert s.count(a)==1
s=s.replace(a,'''        if rows in (27, 30, 33):
            from .ihc_prefetch import triton_ihc_post_pre_rms_norm as prefetch
            logger.info_once(f"HY4 iHC prefetch active {rows}")
            return prefetch(x, *args, token_first=False, warps=4, stride=12,
                            group=2 if rows==30 else 1, preload=3)
'''+a)
compile(s,str(p),'exec')
p.write_text(s)
