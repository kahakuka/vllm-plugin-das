"""Compare native tuned iHC and the specialized pair with identical data."""
import importlib.util
import os
from pathlib import Path
from statistics import median

import torch
import triton

from lease import check
from ihc_group import triton_ihc_post_pre_rms_norm as candidate
from hcu_vllm_das.hy4_constructor import bind_constructor

check()
path = Path(os.environ['PYTHONPATH'])/'vllm/models/hy_v4/amd/triton_ihc.py'
spec = importlib.util.spec_from_file_location('native_ihc', path)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
baseline = bind_constructor(native.triton_ihc_post_pre_rms_norm,
                            dict(_BLOCK_D=2048, _PRE_STAGE1_WARPS=4, _PRE_STAGE2_WARPS=4))


def inputs(rows):
    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, device='cuda', dtype=dtype)
    bf = torch.bfloat16
    return (rand(rows,6144,dtype=bf), rand(rows,4,6144,dtype=bf), rand(rows,4),
            rand(8,24576)*.01, rand(2), rand(8), rand(6144,dtype=bf), 2., 1.e-6, 1.e-6)


def compare(actual):
    return all(torch.equal(x,y) for x,y in zip(ref,actual))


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


import sys
rows=int(sys.argv[1])
torch.manual_seed(296+rows)
options = [(first,4,s,g) for first in (True,False) for s in (9,12,16) for g in (1,2,3) if rows%g==0]
scores = {}
for i in range(3):
    args = inputs(rows)
    ref = baseline(*args)
    t = measure(lambda: baseline(*args))
    print(i,'reference',t)
    for opt in options:
        check()
        try:
            value = measure(lambda: candidate(*args,*opt))
        except triton.runtime.errors.OutOfResources:
            value = None
        print(i, opt, value or 'rejected')
        if value:
            scores.setdefault(opt,[]).append(value/t)
    options = [o for o in options if len(scores.get(o,[]))==i+1]
    options.reverse()
    print(i,'recheck',measure(lambda: baseline(*args)))
for opt in sorted(options,key=lambda o:median(scores[o])):
    if max(scores[opt]) > .98:
        continue
    for j in range(12):
        args = inputs(rows)
        ref = baseline(*args)
        if not compare(candidate(*args,*opt)):
            break
    else:
        print('verified',opt,scores[opt])
print('done')
