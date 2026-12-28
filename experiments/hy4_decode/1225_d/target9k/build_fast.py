import shutil,sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:])
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
def edit(name,old,new):
    file=dst/'hcu_vllm_das'/name
    s=file.read_text()
    assert s.count(old)==1,old
    s=s.replace(old,new)
    compile(s,name,'exec')
    file.write_text(s)
edit('hy4_d576.py','(64,128,True)','(64,64,True)')
edit('block_mla.py','from .split_mla import _merge','from .merge2 import _merge2')
shutil.copyfile('merge2.py',dst/'hcu_vllm_das/merge2.py')
edit('block_mla.py','_merge[(rows,32)](v,m,l,sink,out,om,ol,parts,sink is not None,num_warps=2)','_merge2[(32,rows,2)](v,m,l,sink,out,om,ol,parts,sink is not None,256,True,num_warps=1)')
