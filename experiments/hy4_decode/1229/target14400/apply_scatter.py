"""Apply exact TP2 BF16 reduce-scatter for the five verified decode sizes."""
from pathlib import Path
from statistics import median
import sys
import shutil

src,dst=sys.argv[1:]
assert src in ('focus60','notify60','notify66','joined72','stable60','stable66','stable72') and Path(dst).name==dst
if src.startswith('stable'):
    from read_scatter import rows
else:
    times={}
    for line in Path('logs/probe_tp_scatter.log').read_text().splitlines():
        if line.startswith('exact '):
            _,gpu,m,a,b=line.split()
            times[int(gpu),int(m)]=float(a),float(b)
    assert len(times)==40
    for m in (24,27,30,33,36):
        old,new=zip(*(times[g,m] for g in range(0,16,2)))
        assert median(new)<.98*median(old)
root=Path(dst)
shutil.copytree(src,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/tp_scatter.py'
assert not p.exists()
shutil.copyfile('tp_scatter.py',p)
s=p.read_text()+'''

def reduce_shard(layer,x,standard):
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    rows = x.shape[0]
    if (tp.world_size != 2 or rows not in (48,54,60,66,72)
            or x.shape != (rows,6144) or x.dtype != torch.bfloat16
            or not x.is_contiguous() or x.data_ptr()%16):
        return standard(x,0)
    verified = getattr(layer, "_scatter_verified", ())
    if rows not in verified and torch.cuda.is_current_stream_capturing():
        return standard(x,0)
    if not hasattr(tp, "_hy4_scatter"):
        tp._hy4_scatter = PeerGroup(tp.cpu_group)
    out = tp._hy4_scatter.exchange(x)
    if rows not in verified:
        if not out.equal(standard(x,0)):
            raise RuntimeError(f"HY4 TP2 reduce-scatter mismatch {rows}")
        layer._scatter_verified = (*verified,rows)
        from vllm.logger import init_logger
        init_logger("vllm.hy4.tp").info_once(f"HY4 TP2 reduce-scatter verified {rows}")
    return out
'''
compile(s,str(p),'exec')
p.write_text(s)
p=root/'vllm/models/hy_v4/amd/model.py'
assert not p.is_symlink()
s=p.read_text()
line='            attention_output = tensor_model_parallel_reduce_scatter(attention_output, 0)'
assert s.count(line)==1
s=s.replace(line,'''            from hcu_vllm_das.tp_scatter import reduce_shard
            attention_output = reduce_shard(self, attention_output, tensor_model_parallel_reduce_scatter)''')
compile(s,str(p),'exec')
p.write_text(s)
