"""Re-use the Q input quantization and apply only validated index rotation shapes."""
from pathlib import Path
import shutil
import sys

src,dst=sys.argv[1:]
assert src in ('rotary60','aux60','prefetch60') and Path(dst).name==dst
lines=Path('logs/check_index3.log').read_text().splitlines()
assert 'complete index rotation' in lines
best={}
for line in lines:
    if line.startswith('verified '):
        _,m,g,base,opt=line.split()
        if float(opt)<.9*float(base):
            best[int(m)]=min(best.get(int(m),(float('inf'),0)),(float(opt),int(g)))
plans={k:v[1] for k,v in best.items()}
assert 60 in plans
print(plans)
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
pkg=Path(dst)/'hcu_vllm_das'
shutil.copy2('index_rotate.py',pkg)
p=pkg/'models/hy4_standard/attention.py'
assert not p.is_symlink()
s=p.read_text()
anchor='    def forward(self, hidden_states, qr, positions, rotary_emb):'
method='''    def prepare_inputs(self, hidden_states, qr, positions, rotary_emb):
        from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
        from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
        x, quant = qr if isinstance(qr, tuple) else (qr, None)
        rows = x.size(0)
        group = PLANS.get(rows)
        rotary = getattr(rotary_emb, "rotary", None)
        original = super().prepare_inputs
        if not (group and quant is not None and x.dtype == torch.bfloat16 and x.is_cuda
                and (self.n_head, self.head_dim, self.rope_dim) == (32, 128, 64)
                and self.scale_fmt == "ue8m0" and self.quant_block_size == 128
                and self.softmax_scale == 128 ** -0.5 and positions.shape == (3, rows)
                and getattr(rotary, "mrope_interleaved", False)
                and tuple(rotary.mrope_section) == (12, 10, 10)
                and rotary.head_size == rotary.rotary_dim == 64 and not rotary.is_neox_style
                and getattr(self.wq_b, "_hcu_lightop_int8_witness", None)
                and get_input_quant_key(self.wq_b) == kInt8DynamicTokenSym):
            return original(hidden_states, x, positions, rotary_emb)
        verified = getattr(self, "_index_verified", ())
        if rows not in verified and torch.cuda.is_current_stream_capturing():
            return original(hidden_states, x, positions, rotary_emb)
        from ...index_rotate import run
        q = self.wq_b(quant)[0].view(rows, 32, 128)
        kw = self.wk_weights_proj(hidden_states)[0]
        k = self.k_norm(kw[:, :128])
        cache = rotary._match_cos_sin_cache_dtype(q)
        assert q.dtype == k.dtype == cache.dtype == torch.bfloat16
        assert q.is_contiguous() and k.is_contiguous() and kw.shape == (rows, 160)
        assert kw.stride(1) == 1 and cache.shape[1:] == (64,) and cache.is_contiguous()
        result = run(q, k, kw[:, 128:], positions, cache, group)
        if rows not in verified:
            ref = original(hidden_states, x, positions, rotary_emb)[1:]
            if not all(a.dtype == b.dtype and a.shape == b.shape and
                       a.view(torch.uint8).equal(b.view(torch.uint8)) for a,b in zip(ref,result)):
                raise RuntimeError(f"HY4 index rotation mismatch {rows}")
            self._index_verified = (*verified, rows)
            from vllm.logger import init_logger
            init_logger("vllm.hy4.index").info_once(f"HY4 index rotation verified {rows}")
        return (hidden_states, *result)

'''.replace('PLANS',repr(plans))
assert s.count(anchor)==1
s=s.replace(anchor,method+anchor)
s=s.replace('        q_c = None','        q_c = None\n        index_quant = None')
s=s.replace('                q_in = QuantizedActivation(data, scale, q_c.dtype, q_c.shape, kInt8DynamicTokenSym)',
            '                q_in = QuantizedActivation(data, scale, q_c.dtype, q_c.shape, kInt8DynamicTokenSym)\n                index_quant = q_in')
assert s.count('index_quant =')==2
call='self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)'
assert s.count(call)==1
s=s.replace(call,'self.indexer(hidden_states, (q_c, index_quant) if index_quant is not None else q_c, positions, self.indexer_rope_emb)')
compile(s,str(p),'exec')
p.write_text(s)
