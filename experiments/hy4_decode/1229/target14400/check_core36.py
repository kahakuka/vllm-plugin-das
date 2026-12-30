"""Exercise Core's per-token INT8 rounding against candidate reciprocal forms."""
import torch
import vllm._C_stable_libtorch
from lease import check
check()
torch.manual_seed(151)
for kind in range(6):
    x=torch.randn(36,6144,device='cuda',dtype=torch.bfloat16)
    z=torch.arange(-127,128,device='cuda',dtype=torch.float32)
    if kind==0:x.zero_()
    if kind==1:x*=1.e-8
    if kind==2:x*=.1
    if kind==3:x[:,0]=127.;x[:,1:256]=z+.5
    if kind==4:x[:,0]=254.;x[:,1:256]=2*z+1
    if kind==5:x[:,0]=torch.arange(64,100,device='cuda');x[:,1:256]=(z+.5)/127*x[:,0:1]
    q=torch.empty_like(x,dtype=torch.int8)
    s=x.new_empty((36,1),dtype=torch.float32)
    torch.ops._C.dynamic_scaled_int8_quant(q,x,s,None)
    xf=x.float()
    p=xf.abs().amax(1,keepdim=True)
    print(kind,'peak',p[0].item(),'scale',s[0].item(),'scale diffs',[int((s!=v).sum()) for v in [p/127,p*(1./127)]],
          'q diffs',[int((q!=v.round().clamp(-128,127).to(torch.int8)).sum()) for v in (xf*(127/p),xf*(1/s),xf/s,xf*127/p)],'qzero',q[0,:4].tolist())
