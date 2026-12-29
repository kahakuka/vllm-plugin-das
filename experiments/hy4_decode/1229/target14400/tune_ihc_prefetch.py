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


from ihc_group import triton_ihc_post_pre_rms_norm as base
rows=int(sys.argv[1])
assert rows in (24,27,30,33,36)
torch.manual_seed(477+rows)
group=2 if rows in (30,36) else 1
def baseline():
    return base(*args,rows==36,4,12,group)
def run(opt):
    return candidate(*args,rows==36,4,*opt)
opts=[(12,group,p,v) for p in range(4) for v in (True,False) if v or p]
scores={k:[] for k in opts}
for i in range(16):
    check()
    args=inputs(rows)
    if i==5: args[0].zero_()
    if i==6: args[1].zero_()
    if i==7: args[3].mul_(16.)
    ref=baseline()
    for opt in list(opts):
        if not compare(run(opt)):
            print('mismatch',i,opt)
            opts.remove(opt)
    if i<5:
        t=measure(baseline)
        for opt in list(opts):
            v=measure(lambda:run(opt))
            if v is None:
                opts.remove(opt)
            else:
                scores[opt].append(v/t)
        opts.reverse()
        print('reference us',t)
for opt in opts:
    print('verified',opt,median(scores[opt]),max(scores[opt]))
print('done')
