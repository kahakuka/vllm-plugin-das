"""Compare the fused query tensor to the serving BMM and explicit concatenation."""
from pathlib import Path
import json
from statistics import median
import torch
from qpack72 import pack
from lease import check
from vllm.model_executor.layers.attention.hy4_q44 import run
from vllm import _custom_ops as ops

def bench(g):
    for _ in range(10):
        g.replay()
    a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(150):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/150

def trial(m):
    check()
    x = torch.randn(m,32,256,device='cuda',dtype=torch.bfloat16)
    a,pe = x.split((192,64),-1)
    a = a.transpose(0,1)
    w = torch.randn(32,512,192,device='cuda',dtype=x.dtype).transpose(1,2)
    def old():
        tmp = x.new_empty((m,32,512))
        run(a,w,tmp.transpose(0,1),64,128,64,4,1)
        y = x.new_empty((m,32,576))
        ops.concat_mla_q(tmp,pe,y)
        return y
    ref = old()
    assert torch.equal(ref,torch.cat((torch.bmm(a,w).transpose(0,1),pe),-1))
    configs = [None,(64,128,4),(32,128,4),(32,64,2),(16,64,1),(16,128,2),(32,64,4),(64,64,4)]
    graphs = {}
    for cfg in configs:
        check()
        def run_case():
            return old() if cfg is None else pack(a,w,pe,*cfg)
        if not torch.equal(ref,run_case()):
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run_case()
        graphs[cfg] = graph,out
    times = {cfg:[] for cfg in graphs}
    for i in range(8):
        x.normal_()
        w.normal_()
        if i == 3:
            x[0].zero_()
            x[-1].fill_(-1)
        ref = old()
        for cfg in list(graphs)[::(-1 if i%2 else 1)]:
            g,out = graphs[cfg]
            times[cfg].append(bench(g))
            assert out.equal(ref)
    ratios = {}
    for cfg,values in times.items():
        ratio = max(median(values[j:j+4])/median(times[None][j:j+4]) for j in (0,4))
        print(m,cfg,round(median(values),3),round(ratio,4),'exact')
        ratios[cfg] = ratio
    best = min(ratios,key=ratios.get)
    return best if ratios[best]<.97 else None

check()
torch.manual_seed(241)
choices={m:trial(m) for m in (72,48,54,60,66)}
print('verified',choices)
Path('qpack72.tmp').write_text(json.dumps(choices))
Path('qpack72.tmp').replace('qpack72.json')
