import os
from lease import check
check()
os.environ['HIP_VISIBLE_DEVICES']='4'
import torch
import ihc_test as k
torch.manual_seed(283)
def r(*size,dt=torch.float32):
    return torch.randn(size,dtype=dt,device='cuda')
k._PRE_STAGE1_WARPS=k._PRE_STAGE2_WARPS=4
bf=torch.bfloat16
w,sc,base,norm=r(8,24576)*0.01,r(2),r(8),r(6144,dt=bf)
for n in (16,12,8,4,2,1):
    check()
    x,y,p=r(n,6144,dt=bf),r(n,4,6144,dt=bf),r(n,4)
    k._BLOCK_D=1024
    out=k.triton_ihc_post(x,y,p)
    z,g=k.triton_ihc_pre(out,w,sc,base,1.,1.e-6,1.e-5)
    normed=(z.float()*torch.rsqrt(z.float().square().mean(-1,keepdim=True)+1.e-5)*norm.float()).bfloat16()
    k._BLOCK_D=2048
    zz,gg,oo=k.triton_ihc_post_pre_rms_norm(x,y,p,w,sc,base,norm,1.,1.e-6,1.e-5)
    errs=[float((l.float()-m.float()).norm()/l.float().norm()) for l,m in [(out,oo),(g,gg),(normed,zz)]]
    print(n,'relative L2',errs)
    assert max(errs)<1.e-3
