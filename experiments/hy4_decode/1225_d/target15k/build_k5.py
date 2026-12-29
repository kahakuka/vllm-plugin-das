"""Port the wide TP2 paths to 6 verification rows per request (5 drafts)."""
import difflib
from pathlib import Path
import shutil

base = Path('wide56')
dest = Path('k5')
shutil.copytree(base,dest,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))

Path('k5.patch').write_text('')

def change(rel,*edits):
    path=dest/rel
    assert not path.is_symlink()
    old=text=path.read_text()
    for a,b in edits:
        assert text.count(a)==1,(rel,a)
        text=text.replace(a,b)
    compile(text,rel,'exec')
    path.write_text(text)
    with open('k5.patch','a') as out:
        out.writelines(difflib.unified_diff(old.splitlines(True),text.splitlines(True),'a/'+rel,'b/'+rel))

change('hcu_vllm_das/hy4_d576.py',('q.shape[0] <= 56','q.shape[0] <= 84'))
change('vllm/model_executor/layers/hy4_head.py',
       ('32, 36, 40, 44, 48, 52, 56)', '36, 42, 48, 54, 60, 66, 72, 78, 84)'))
change('vllm/model_executor/layers/attention/hy4_q44.py',
       ('(44, 48, 52, 56)', '(36, 42, 48, 54, 60, 66, 72, 78, 84)'))
change('vllm/v1/attention/backends/mla/indexer.py',
       ('next_n == 4 and current_platform.is_rocm()', 'next_n == 6 and current_platform.is_rocm()'))
change('vllm/model_executor/layers/sparse_attn_indexer.py',
       ('and next_n == 4','and next_n == 6'))
change('hcu_vllm_das/mqa_group.py',('n!=4','n!=6'),('n==4','n==6'),
       ('t,out,4,64,128,4,2)','t,out,2,64,128,4,2)'))
