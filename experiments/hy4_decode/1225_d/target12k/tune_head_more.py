"""Test the same TP2 head tiles on nearby batches, including incomplete waves."""
import torch
from lease import check
from tune_head import bench, project

check()
torch.manual_seed(1228)
w = torch.randn(60416, 6144, dtype=torch.bfloat16, device='cuda')
for m in (8, 9, 10, 11, 12, 32, 36, 40, 44, 48):
    check()
    a = torch.randn(m, 6144, device=w.device, dtype=w.dtype)
    base, ref = bench(lambda: torch.mm(a, w.t(), out_dtype=torch.float32))
    bm = 16 if m <= 16 else 64
    us, y = bench(lambda: project(a, w, bm, 64, 128, 2, 1))
    print(m, base, us, torch.equal(ref, y), (ref - y).abs().max().item())

