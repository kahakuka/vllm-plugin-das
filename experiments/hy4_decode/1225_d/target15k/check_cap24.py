"""Compare every live output row for the K5 TP2 sharded expert workspace."""
from lease import check
from tune_hipc52 import sample


def compare(n, k, cases):
    import torch
    from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc as gemm

    config = dict(MODE=1322, PERSISTENT_MULTIPLIER=8)
    a = (torch.randint(-127,128,(16,768,k),dtype=torch.int8), torch.rand(16,768,1)/100)
    compact = tuple(x[:,:384].contiguous() for x in a)
    weights = (torch.randint(-127,128,(16,n,k//2),dtype=torch.int8), torch.rand(16,n,1)/100)
    ref = torch.empty(16,768,n,dtype=torch.bfloat16)
    out = torch.empty(16,384,n,dtype=torch.bfloat16)
    rows = torch.arange(384)[None,:]
    for counts in cases:
        check()
        ref.fill_(float('nan'))
        out.fill_(float('nan'))
        gemm(a, weights, ref, counts, 16, config=config)
        gemm(compact, weights, out, counts, 16, config=config)
        mask = rows < counts[:,None]
        live = out[mask]
        assert torch.isfinite(live).all() and torch.equal(live, ref[:,:384][mask])
    print(n,k,'identical live rows for',len(cases),'cases')


if __name__ == '__main__':
    check()
    import torch
    torch.manual_seed(1229)
    torch.set_default_device('cuda')
    cases = [torch.tensor(c) for step in (384,512,640,768) for c in sample(step,48)]
    cases.append(torch.tensor([0,1,2,15,16,17,23,24,31,32,33,64,128,256,383,384],dtype=torch.int32))
    for n,k in [(4096,6144),(6144,2048)]:
        compare(n,k,cases)
