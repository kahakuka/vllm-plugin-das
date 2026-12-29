"""Replay the actual iHC launch against the candidate with identical inputs."""
import sys
from statistics import median
import torch
from lease import check
from ihc_prefetch import triton_ihc_post_pre_rms_norm as candidate

def inputs(rows):
    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, device='cuda', dtype=dtype)
    bf = torch.bfloat16
    return (rand(rows,6144,dtype=bf), rand(rows,4,6144,dtype=bf), rand(rows,4),
            rand(8,24576)*.01, rand(2), rand(8), rand(6144,dtype=bf), 2., 1.e-6, 1.e-6)


def compare(actual):
    return len(ref)==len(actual) and all(torch.equal(x,y) for x,y in zip(ref,actual))


def measure(fn):
    if not compare(fn()):
        return None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        result = fn()
    for _ in range(5):
        g.replay()
    if not compare(result):
        return None
    a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    for _ in range(7):
        a.record()
        for _ in range(100):
            g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b)*10)
    return round(median(times), 3)


from cast36 import triton_ihc_post_pre_rms_norm as fused
from ihc_group import triton_ihc_post_pre_rms_norm as original
torch.manual_seed(47036)
def baseline():
    a,b,c=candidate(*args,True,4,12,2,3,False)
    return a,b,c,a.float()
def run():
    return fused(*args,True,4,12,2,3,False)
scores=[]
for i in range(24):
    check()
    args=inputs(36)
    if i==5: args[0].zero_()
    if i==6: args[1].zero_()
    if i==7: args[3].mul_(16.)
    a,b,c=original(*args,True,4,12,2)
    ref=a,b,c,a.float()
    assert compare(baseline()) and compare(run())
    if i<7:
        t,u=(measure(baseline),measure(run)) if i%2 else tuple(reversed((measure(run),measure(baseline))))
        scores.append(u/t)
        print('us',t,u)
print('verified cast36 over 24 inputs, median ratio',median(scores))
