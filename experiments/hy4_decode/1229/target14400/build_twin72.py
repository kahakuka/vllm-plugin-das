"""Use adjacent Q and index-Q views for the 72-token graph."""
from pathlib import Path
import shutil,py_compile
root=Path('twin72')
assert 'verified strided joint Q 72 42 shards' in Path('logs/strided_q72.log').read_text()
shutil.copytree('swift72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
def edit(rel,changes):
    path=root/rel
    assert not path.is_symlink() and path.resolve().is_relative_to(root.resolve())
    s=path.read_text()
    for a,b in changes:
        assert a in s,a
        s=s.replace(a,b)
    path.write_text(s)
    py_compile.compile(str(path),doraise=True)

shutil.copyfile('joint_qb.py',root/'hcu_vllm_das/twin_qb.py')
edit('hcu_vllm_das/twin_qb.py',[
    ('return a(q_in)[0],q_c','return a(q_in)[0],q_in'),
    ('    target,index=target.contiguous(),index.contiguous()\n',''),
    ('return target,(q_c,index)','return target,index'),
    ('HY4 joint Q verified','HY4 joint Q views verified')])
edit('hcu_vllm_das/models/hy4_standard/attention.py',[
    ('        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture\n        if Breakable','        if Breakable'),
    ('        gate_score = None\n        kv_c_normed', '        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture\n        gate_score = None\n        kv_c_normed'),
    ('            q = self.q_b_proj(q_in)[0]', '''            if (rows == 72 and index_quant is not None and self.indexer is not None
                    and self.is_sparse and not self.skip_topk and llama_4_scaling is None
                    and BreakableCUDAGraphCapture.current() is None):
                from ...twin_qb import joined
                q, index_quant = joined(self, q_in, q_c)
            else:
                q = self.q_b_proj(q_in)[0]'''),
    ('q = self.wq_b(quant)[0].view','q = (quant if isinstance(quant, torch.Tensor) else self.wq_b(quant)[0]).view'),
    ('assert q.is_contiguous() and k.is_contiguous()', 'assert q.stride() in ((4096, 128, 1), (12288, 128, 1)) and k.is_contiguous()'),
    ('and q.is_contiguous() and k_pe.shape','and q.stride() in ((8192, 256, 1), (12288, 256, 1)) and k_pe.shape')])
edit('hcu_vllm_das/index_rotate.py',[
    ('PT:tl.constexpr,G:', 'PT:tl.constexpr,QS:tl.constexpr,G:'),
    ('tl.load(Q+idx','tl.load(Q+row*(QS-4096)+idx'),
    ('torch.empty_like(q)','torch.empty_like(q,memory_format=torch.contiguous_format)'),
    ('*p.stride(),g,','*p.stride(),q.stride(0),g,')])
edit('vllm/model_executor/layers/attention/qpack72.py',[
    ('M: tl.constexpr, BM:', 'M: tl.constexpr, STRIDE: tl.constexpr, BM:'),
    ('* 8192 +','* STRIDE +'),
    ('a.stride() == (256, 8192, 1)','a.stride() in ((256, 8192, 1), (256, 12288, 1))'),
    ('pe.stride() == (8192, 256, 1)','pe.stride() == (a.stride(1), 256, 1)'),
    ('pe, y, m, bm,','pe, y, m, a.stride(1), bm,')])
