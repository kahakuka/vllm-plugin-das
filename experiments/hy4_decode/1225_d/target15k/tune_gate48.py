"""Gate, quantization and BMM checks for 48 target rows on a free device."""
from statistics import median
import torch
import triton
import os
import sys
from lease import check
from gate48 import quant
from hcu_vllm_das.fused_gate import gate
from lightop.quant import per_token_quant_int8


def bench(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    for _ in range(5):
        graph.replay()
    samples = []
    u, v = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(7):
        u.record()
        for _ in range(40):
            graph.replay()
        v.record()
        v.synchronize()
        samples.append(u.elapsed_time(v) * 25)
    if isinstance(result, torch.Tensor):
        result = (result,)
    return round(median(samples), 3), tuple(y.clone() for y in result)


def rand(*dims):
    return torch.randn(*dims, dtype=torch.bfloat16, device='cuda')


def check_gate():
    options = [4, 8, 16]
    for trial in range(16):
        check()
        x = rand(48, 8192)
        g = rand(48, 10816 if trial % 2 == 0 else 8192)[:, -8192:]
        x[0].zero_()
        x[1].mul_(1e-12)
        g[2:7].mul_(80)
        x[7:10].mul_(1000)
        baseline = lambda: per_token_quant_int8(gate(x, g))
        if trial < 4:
            base, ref = bench(baseline)
            print('gate', trial, g.stride(0), 'base', base)
        else:
            ref = baseline()
        for w in list(options):
            try:
                if trial < 4:
                    us, pair = bench(lambda: quant(x, g, w))
                    print('gate', trial, w, us, round(us / base, 4))
                else:
                    pair = quant(x, g, w)
                diff = [(a != b).sum().item() for a,b in zip(pair,ref)]
                if any(diff):
                    print('rejected', w, diff)
                    options.remove(w)
            except triton.runtime.errors.OutOfResources:
                options.remove(w)
    print('gate verified', options)


if __name__ == '__main__':
    check()
    torch.manual_seed(4829)
    check_gate()
    sys.path.insert(0, os.path.join(os.environ['PYTHONPATH'], 'vllm/model_executor/layers/attention'))
    from hy4_q44 import run
    for name, x, w in [('q', rand(48, 32, 256)[:, :, :192], rand(32, 512, 192).transpose(1, 2)),
                       ('v', rand(48, 32, 512), rand(32, 512, 256))]:
        a = x.transpose(0, 1)
        y = torch.empty((48, 32, w.shape[2]), device=x.device, dtype=x.dtype).transpose(0, 1)
        base, (ref,) = bench(lambda: torch.bmm(a, w, out=y))
        print(name, 'torch.bmm', base, a.stride(), w.stride(), y.stride())
        for bm in (16, 32, 64):
            for bn, bk, warps, stages in [(32, 64, 1, 1), (64, 64, 2, 1),
                                          (64, 64, 2, 2), (128, 64, 4, 1),
                                          (64, 32, 2, 1), (128, 32, 4, 2)]:
                check()
                params = (bm, bn, bk, warps, stages)
                try:
                    us, (actual,) = bench(lambda: run(a, w, y, *params))
                    print(name, params, us, torch.equal(ref, actual),
                          (ref != actual).sum().item())
                except triton.runtime.errors.OutOfResources:
                    print('oversized', params)
        print(name, 'torch.bmm end', bench(lambda: torch.bmm(a, w, out=y))[0])
