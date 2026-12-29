"""Run between services. Accept only faster, bit-identical INT8 projection plans."""
from pathlib import Path
from statistics import median
import shutil
import torch
from hcu_adapter.kernels import int8_scaled_mm_cpp as mm
from lease import check

def bench(run):
    assert run() is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for _ in range(8):
        graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(60):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 60)
    return median(samples), out.clone()

check()
torch.manual_seed(133)
root = Path.cwd() / 'lt72_build'
shutil.copytree('lt_wide', root)
mm._library().plan_root = root
print('M N K default_us tuned_us equal keep')
for m in (72, 54, 60, 66, 36, 27, 30, 33):
    for n, k in [(10816,6144), (6144,8192), (6144,2048), (8192,2048),
                 (4096,2048), (4096,6144), (160,6144), (12288,2048)]:
        if m < 48 and (n,k) not in ((4096,6144),(6144,2048),(160,6144)):
            continue
        if (root / 'gfx938_64' / f'{m}_{n}_{k}.plan').exists():
            continue
        check()
        a = torch.randint(-127,128,(m,k),device='cuda',dtype=torch.int8)
        w = torch.randint(-127,128,(n,k),device='cuda',dtype=torch.int8)
        sa = torch.rand((m,1),device='cuda') / 100
        sw = torch.rand((n,1),device='cuda') / 100
        def run():
            return mm.try_scaled_mm(a,w,sa,sw)
        base, ref = bench(run)
        refs=[]
        for scale in (0.,.007,1.):
            sa.fill_(scale)
            refs.append(run().clone())
        mm.try_scaled_mm(a,w,sa,sw,tune=True)
        tuned, y = bench(run)
        path = root / 'gfx938_64' / f'{m}_{n}_{k}.plan'
        equal = refs[-1].equal(y)
        for scale,reference in zip((0.,.007,1.),refs):
            sa.fill_(scale)
            equal = equal and run().equal(reference)
        keep = equal and tuned < base * .98 and path.exists()
        if not keep:
            path.unlink(missing_ok=True)
        print(m, n, k, round(base,2), round(tuned,2), equal, keep, flush=True)
check()
root.rename('lt72')
