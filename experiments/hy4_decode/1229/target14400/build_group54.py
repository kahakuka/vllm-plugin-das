"""Use exact iHC schedules and right-size expert capacity for nine requests per DP."""
import json
from pathlib import Path
import shutil
from difflib import unified_diff

assert 'verified vproj72' in Path('logs/check_value.log').read_text()
assert json.loads(Path('hipc54.json').read_text())==[{'MODE':1322,'PERSISTENT_MULTIPLIER':m} for m in (8,6)]
for n,opt in [(24, (False,4,12,1)),(27,(False,4,12,1)),(30,(False,4,12,2)),(36,(True,4,12,2))]:
    assert f'verified {opt} ' in Path(f'logs/group{n}.log').read_text()

root=Path('group54')
shutil.copytree('vproj72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
patch=[]
def edit(name,before,after):
    p=root/'hcu_vllm_das'/name
    old=p.read_text() if p.exists() else ''
    assert not p.is_symlink() and old.count(before)==1
    new=old.replace(before,after)
    compile(new,str(p),'exec')
    p.write_text(new)
    rel='hcu_vllm_das/'+name
    patch.extend(unified_diff(old.splitlines(True),new.splitlines(True),
                              'a/'+rel if old else '/dev/null','b/'+rel,n=0))
edit('ihc_group.py','',Path('ihc_group.py').read_text())
edit('hy4_ll_experts.py','((16, 768), (16, 1152))','((16, 768), (16, 864), (16, 1152))')
old='tuned_chain = bind_constructor(kernels.triton_ihc_post_pre_rms_norm, dict(_LAUNCH, _BLOCK_D=2048))'
edit('hy4_ihc_launch.py',old,'_base_'+old+'''


def tuned_chain(x, *args, **kwargs):
    rows=x.shape[0]
    if (x.shape==(rows,6144) and rows in (24,27,30,36)
            and x.dtype==torch.bfloat16 and not kwargs and args[0].shape==(rows,4,6144)):
        from .ihc_group import triton_ihc_post_pre_rms_norm
        logger.info_once(f"HY4 iHC group active {rows}")
        return triton_ihc_post_pre_rms_norm(
            x,*args,token_first=rows==36,warps=4,stride=12,group=2 if rows>=30 else 1)
    return _base_tuned_chain(x,*args,**kwargs)''')
Path('group54.patch').write_text(''.join(patch))
