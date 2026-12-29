"""Test whether the stock HIPC down projection supports DeepEP's padded output stride."""
from lease import check
check()
import torch
from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc as gemm
torch.manual_seed(1229)
torch.set_default_device('cuda')
for m,hint in [(1152,32),(768,16)]:
    check()
    x=(torch.randint(-127,128,(16,m,2048),dtype=torch.int8),torch.rand(16,m,1)/100)
    w=(torch.randint(-127,128,(16,6144,1024),dtype=torch.int8),torch.rand(16,6144,1)/100)
    c=torch.tensor([0,1,2,3,4,5,8,12,15,16,17,24,32,48,79,129],dtype=torch.int32)
    mask=torch.arange(m)[None,:]<c[:,None]
    ref=torch.full((16,m,6144),float('nan'),dtype=torch.bfloat16)
    storage=torch.full((16,m,6240),-111.,dtype=torch.bfloat16)
    cfg=dict(MODE=1322,PERSISTENT_MULTIPLIER=6)
    gemm(x,w,ref,c,hint,config=cfg)
    assert torch.isfinite(ref[mask]).all()
    try:
        gemm(x,w,storage[:,:,:6144],c,hint,config=cfg)
        eq=ref[mask].equal(storage[:,:,:6144][mask])
        clean=(storage[:,:,6144:]==-111.).all().item()
        print('stride',m,'equal',eq,'padding unchanged',clean)
    except RuntimeError as e:
        print('unsupported',m,str(e).splitlines()[0])
