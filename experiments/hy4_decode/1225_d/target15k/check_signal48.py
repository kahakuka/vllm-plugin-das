"""Check HIPC down projection completion counts on valid 64-row tiles."""
import torch
from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc as gemm
from lease import check

check()
torch.cuda.set_device(0)
torch.manual_seed(611)
torch.set_default_device('cuda')
e,m,n,k = 16,768,6144,2048
a = torch.randint(-127,128,(e,m,k),dtype=torch.int8), torch.rand(e,m,1)/100
b = torch.randint(-127,128,(e,n,k//2),dtype=torch.int8), torch.rand(e,n,1)/100
d = torch.empty((e,m,n),dtype=torch.bfloat16)
ref = torch.empty_like(d)
signal = torch.zeros(e*(m//64),dtype=torch.int32)
counts = torch.tensor([0,1,15,16,17,31,32,33,63,64,65,127,128,129,256,384],dtype=torch.int32)
cfg = dict(MODE=1322,PERSISTENT_MULTIPLIER=6)

def project():
    signal.zero_()
    return gemm(a,b,d,counts,16,config=cfg,enable_overlap=True,signal=signal)

block,limit = project()
print('raw block/threshold',block,limit,flush=True)
assert 0 < block <= 64 and 64%block == 0 and limit > 0
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    project()
for i in range(10):
    check()
    if i:
        counts.random_(0,385)
    d.fill_(float('nan'))
    gemm(a,b,ref,counts,16,config=cfg)
    graph.replay()
    live = torch.arange(m)[None,:] < counts[:,None]
    assert d[live].equal(ref[live])
    active = torch.arange(0,m,64)[None,:] < counts[:,None]
    values = signal.view(e,-1)[active]
    print(i,'live tile signals',values.unique().tolist())
    assert (values == limit*(64//block)).all()
print('verified signal48',64,limit*(64//block))
