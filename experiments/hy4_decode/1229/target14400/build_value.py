"""Use only V projection schedules matching the native output on graph replay."""
import json
from difflib import unified_diff
from pathlib import Path
import shutil

p=Path('vllm/model_executor/layers/attention')
spec=json.loads(Path('value72.json').read_text())
a=[32,64,64,1,False,2,2]
b=[32,128,64,1,False,4,2]
assert spec=={'48':None,'54':a,'60':a,'66':b,'72':b}
log=Path('logs/tune_value72.log').read_text()
for m,cfg in spec.items():
    if cfg:
        assert f'verified {m} {tuple(cfg)} ' in log
root=Path('vproj72')
shutil.copytree('tiled72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
v=Path('value72.py').read_text()+'''

def try_project(x, w, out):
    m=x.shape[1]
    if not (m in (54,60,66,72) and x.shape==(32,m,512)
            and w.shape==(32,512,256) and out.shape==(m,32,256)
            and x.stride()==(512,16384,1) and w.is_contiguous() and out.is_contiguous()
            and x.is_cuda and x.dtype==w.dtype==out.dtype==torch.bfloat16):
        return False
    cfg=(32,64,64,1,False,2,2) if m<=60 else (32,128,64,1,False,4,2)
    project(x,w,out,*cfg)
    if m not in _seen:
        if torch.cuda.is_current_stream_capturing():
            print('HY4 V projection captured',m,flush=True)
        else:
            ref=torch.empty_like(out)
            torch.bmm(x,w,out=ref.transpose(0,1))
            assert torch.equal(out,ref)
            print('HY4 V projection verified',m,flush=True)
        _seen.add(m)
    return True
'''
v=v.replace('import triton\n','import torch\nimport triton\n\n_seen=set()\n')
src=(root/p/'mla_attention.py').read_text()
old='            torch.bmm(x, self.W_UV, out=out.transpose(0, 1))'
assert src.count(old)==1
new=src.replace(old,'''            from .value72 import try_project
            if not try_project(x, self.W_UV, out):
    '''+old)
patch=[]
for name,before,after in [('value72.py','',v),('mla_attention.py',src,new)]:
    path=p/name
    compile(after,str(path),'exec')
    (root/path).write_text(after)
    patch.extend(unified_diff(before.splitlines(True),after.splitlines(True),
                             'a/'+str(path) if before else '/dev/null','b/'+str(path),n=0))
name=Path('hcu_vllm_das/models/hy4_standard/attention.py')
src=(root/name).read_text()
out=src.replace('init_logger(__name__).info_once("HY4 K5 gate72','init_logger("vllm.hy4.gate").info_once("HY4 K5 gate72')
assert out.count('vllm.hy4.gate')==2
compile(out,str(name),'exec')
(root/name).write_text(out)
patch.extend(unified_diff(src.splitlines(True),out.splitlines(True),'a/'+str(name),'b/'+str(name),n=0))
Path('vproj72.patch').write_text(''.join(patch))
