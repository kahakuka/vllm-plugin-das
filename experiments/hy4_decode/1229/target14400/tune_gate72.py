"""Gate, quantization and BMM checks for K5 target rows on a free device."""
from statistics import median
import torch
import triton
import os
import sys
from lease import check
from gate72 import quant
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


def check_gate(m):
    options = [4, 8, 16]
    for trial in range(16):
        check()
        x = rand(m, 8192)
        g = rand(m, 10816 if trial % 2 == 0 else 8192)[:, -8192:]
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
    print('gate verified',m,options)


if __name__ == '__main__':
    check()
    torch.manual_seed(4829)
    for m in (72, 48, 54, 60, 66):
        check_gate(m)
