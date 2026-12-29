"""Extend verified TP2 and D576 paths to 9, 10 and 11 full K5 requests."""
from pathlib import Path
from difflib import unified_diff
import shutil

dest=Path('mid72')
shutil.copytree('hipc72',dest,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
patch=[]
for name in ('hcu_vllm_das/hy4_d576.py','hcu_vllm_das/block_mla.py',
             'vllm/distributed/device_communicators/cuda_communicator.py',
             'vllm/model_executor/layers/fused_moe/runner/shared_experts.py',
             'vllm/model_executor/layers/fused_moe/modular_kernel.py'):
    p=dest/name
    src=p.read_text()
    out=src.replace('(48, 72)','(48, 54, 60, 66, 72)').replace('(48,72)','(48,54,60,66,72)')
    for n,start in [(6144,24),(6144,48),(2048,24)]:
        old=((start,n),(start*3//2,n))
        new=tuple((m,n) for m in range(start,start*3//2+1,start//8))
        out=out.replace(str(old),str(new))
    assert src!=out
    compile(out,name,'exec')
    p.write_text(out)
    patch.extend(unified_diff(src.splitlines(True),out.splitlines(True),'a/'+name,'b/'+name,n=0))
Path('mid72.patch').write_text(''.join(patch))
