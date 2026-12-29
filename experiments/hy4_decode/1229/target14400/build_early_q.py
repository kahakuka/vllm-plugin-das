"""Pack Q during sparse indexing. Preserve the original path on partial batches."""
from pathlib import Path
import shutil
import json
import sys

src,name=sys.argv[1:]
assert src in ('rope60','peer60') and name==Path(name).name
root=Path(name)
shutil.copytree(src,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
def edit(file, edits):
    p=root/file
    assert not p.is_symlink()
    s=p.read_text()
    for before,after in edits:
        assert s.count(before)==1,before
        s=s.replace(before,after)
    compile(s,str(p),'exec')
    p.write_text(s)

a='hcu_vllm_das/models/hy4_standard/attention.py'
if src=='peer60':
    shutil.copy2(Path('rope60')/a,root/a)
m='vllm/model_executor/layers/attention/mla_attention.py'
cfg={int(k):tuple(v) for k,v in json.loads(Path('qpack72.json').read_text()).items()}
assert repr(cfg) in (root/m).read_text()
call='            attn_out = self.mla_attn(q, kv_c_normed, k_pe, output_shape=output_shape)'
qk='                    q, k_pe = project_rotary(self.q_b_proj(q_in)[0], kv_lora[:, 512:])'
edit(a,[
    ('        indexed = False','        indexed = False\n        early_q = None'),
    (qk,qk+'''
                    if llama_4_scaling is None and self.mla_attn.q_pad_num_heads is None:
                        from vllm.model_executor.layers.attention.qpack72 import pack
                        cfg = '''+repr(cfg)+'''[rows]
                        early_q = pack(q[..., :192].transpose(0, 1), self.mla_attn.W_UK_T, q[..., 192:], *cfg)'''),
    ('                    q.record_stream(main)','''                    q.record_stream(main)
                    if early_q is not None:
                        early_q.record_stream(main)'''),
    (call,'''            if early_q is None:
                attn_out = self.mla_attn(q, kv_c_normed, k_pe, output_shape=output_shape)
            else:
                self.mla_attn._hy4_early_q = early_q
                try:
                    attn_out = self.mla_attn(q, kv_c_normed, k_pe, output_shape=output_shape)
                finally:
                    self.mla_attn._hy4_early_q = None''')])
edit(m,[('                        packed_q = pack(mqa_q_nope, W_UK_T, mqa_q_pe, *cfg)','''                        early = getattr(self, "_hy4_early_q", None)
                        if early is not None and early.shape == (B, N, 576):
                            if not torch.cuda.is_current_stream_capturing():
                                ref = pack(mqa_q_nope, W_UK_T, mqa_q_pe, *cfg)
                                if ref is None or not early.equal(ref):
                                    raise RuntimeError("HY4 early Q mismatch")
                                logger.info_once(f"HY4 early Q verified {B}")
                            packed_q = early
                        else:
                            packed_q = pack(mqa_q_nope, W_UK_T, mqa_q_pe, *cfg)''')])
