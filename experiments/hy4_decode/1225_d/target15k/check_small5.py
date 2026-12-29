"""Compare both TP shards with full-vocabulary argmax for the added draft sizes."""
import torch
from lease import check
from vllm.model_executor.layers.hy4_head import apply

check()
torch.manual_seed(1229)
weights=torch.randn(2,60416,6144,device='cuda',dtype=torch.bfloat16)
for m in (4,5,6,7):
    check()
    x=torch.randn(m,6144,device='cuda',dtype=torch.bfloat16)
    ref=torch.cat([torch.mm(x,w.t(),out_dtype=torch.float32) for w in weights],dim=1)
    parts=[apply(x,w) for w in weights]
    assert torch.equal(torch.cat(parts,dim=1),ref)
    vals,idx=torch.stack(parts,dim=1).max(-1)
    idx[:,1]+=60416
    pick=idx.gather(1,vals.argmax(-1,keepdim=True)).flatten()
    assert torch.equal(pick,ref.argmax(-1))
    print('PASS logits and top token',m,flush=True)
