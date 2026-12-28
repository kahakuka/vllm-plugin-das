import os,sys,time
from pathlib import Path
from lease import check
os.environ['HIP_VISIBLE_DEVICES']='4'
while not Path('runs/'+sys.argv[1]+'/done').exists():
    check()
    time.sleep(1)
import torch
import triton
import triton.language as tl
from importlib.util import spec_from_file_location,module_from_spec
src=Path('tp2rs/vllm/models/hy_v4/amd/triton_ihc.py').read_text()
src=src.replace('from vllm import envs','').replace('from vllm.platforms import current_platform','').replace('from vllm.triton_utils import HAS_TRITON, tl, triton','import triton, triton.language as tl')
Path('ihc_test.py').write_text(src)
import ihc_test as k
torch.manual_seed(71)
def rnd(*shape,dtype=torch.float32):
    return torch.randn(shape,device='cuda',dtype=dtype)
bf=torch.bfloat16
x=rnd(16,6144,dtype=bf)
r=rnd(16,4,6144,dtype=bf)
p=rnd(16,4)
w=rnd(8,24576)*0.01
sc=rnd(2)
base=rnd(8)
norm=rnd(6144,dtype=bf)
def f():
    return k.triton_ihc_post_pre_rms_norm(x,r,p,w,sc,base,norm,1.,1.e-6,1.e-6)
def bench(fn):
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(8):out=fn()
    for i in range(4):g.replay()
    a.record()
    for _ in range(80):g.replay()
    b.record();b.synchronize()
    return round(a.elapsed_time(b)*1000/640,2)
k._PRE_STAGE1_WARPS=4
ref=f()
for sz,wd in [(1024,1024),(1024,2048),(512,1024),(2048,1024),(1024,512)]:
    k._BLOCK_K=sz
    k._BLOCK_D=wd
    for a,b in [(4,4),(4,8),(2,4),(2,8),(1,4),(1,8),(4,16),(8,8)]:
        k._PRE_STAGE1_WARPS=a
        k._PRE_STAGE2_WARPS=b
        check()
        try:
            y=f()
            print(sz,wd,a,b,bench(f),[torch.equal(i,j) for i,j in zip(y,ref)],(ref[0].float()-y[0]).norm().item()/ref[0].float().norm().item())
        except triton.runtime.errors.OutOfResources:pass
