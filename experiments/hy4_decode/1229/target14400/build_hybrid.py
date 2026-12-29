"""Use measured single-launch projection+RoPE and gate+scale paths."""
import json
import shutil
from pathlib import Path
from difflib import unified_diff

dest=Path('hybrid72')
cfg={int(k):tuple(v) for k,v in json.loads(Path('qpack72.json').read_text()).items() if v}
assert set(cfg)=={48,54,60,66,72}
assert 'verified '+repr(cfg) in Path('logs/tune_qpack72.log').read_text()
for m in (48,54,60,66):
    assert f'gate verified {m} [4, 8, 16]' in Path('logs/tune_gate72.log').read_text()
shutil.copytree('mid72',dest,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
patch=[]
def update(name,src):
    f=dest/name
    old=f.read_text() if f.exists() else ''
    assert old!=src
    compile(src,name,'exec')
    patch.extend(unified_diff(old.splitlines(True),src.splitlines(True),'a/'+name if old else '/dev/null','b/'+name,n=0))
    f.write_text(src)

folder='vllm/model_executor/layers/attention/'
update(folder+'qpack72.py',Path('qpack72.py').read_text())
name=folder+'mla_attention.py'
s=(dest/name).read_text()
s=s.replace('            mqa_q_nope, mqa_q_pe = mqa_q.split(', '            packed_q = None\n            mqa_q_nope, mqa_q_pe = mqa_q.split(')
start=s.index('                    mqa_ql_nope = mqa_q_nope.new_empty((B, N, L))')
end=s.index('\n\n',start)
s=s[:start]+f'''                    cfg = {cfg!r}.get(B)
                    if (cfg and not fp8_attention and not qrep_decode
                            and self.impl.is_sparse and self.impl.dcp_world_size == 1):
                        from .qpack72 import pack
                        packed_q = pack(mqa_q_nope, W_UK_T, mqa_q_pe, *cfg)
                    if packed_q is None:
                        mqa_ql_nope = mqa_q_nope.new_empty((B, N, L))
                        from .hy4_q44 import query
                        query(mqa_q_nope, W_UK_T, out=mqa_ql_nope.transpose(0, 1))
                    else:
                        logger.info_once("HY4 K5 qpack72 active")
                        mqa_ql_nope = packed_q[..., :512]'''+s[end:]
s=s.replace('mqa_q = (mqa_ql_nope, mqa_q_pe)','mqa_q = packed_q if packed_q is not None else (mqa_ql_nope, mqa_q_pe)')
assert s.count('packed_q if')==1
update(name,s)
update('hcu_vllm_das/gate72.py',Path('gate72.py').read_text())
rel = 'hcu_vllm_das/models/hy4_standard/attention.py'
file = dest / rel
original = file.read_text()
anchor = '                    attn_out = gate(attn_out, gate_score)'
assert original.count(anchor) == 1
updated = original.replace(anchor, '''                    from vllm.model_executor.layers.fusion.quant_activation import (
                        QuantizedActivation, get_input_quant_key,
                    )
                    from vllm.model_executor.layers.quantization.utils.quant_utils import (
                        kInt8DynamicTokenSym,
                    )
                    if (attn_out.shape == gate_score.shape == (attn_out.shape[0], 8192)
                            and attn_out.shape[0] in (48, 54, 60, 66)
                            and attn_out.dtype == gate_score.dtype == torch.bfloat16
                            and attn_out.is_contiguous() and gate_score.stride(1) == 1
                            and self.o_proj.input_is_parallel
                            and getattr(self.o_proj, "_hcu_lightop_int8_witness", None)
                            and get_input_quant_key(self.o_proj) == kInt8DynamicTokenSym):
                        from ...gate72 import quant
                        data, scale = quant(attn_out, gate_score, 8)
                        if getattr(self, "_gate72_checked", None) != attn_out.shape[0]:
                            if torch.cuda.is_current_stream_capturing():
                                from vllm.logger import init_logger
                                init_logger(__name__).info_once("HY4 K5 gate72 captured")
                            else:
                                from lightop.quant import per_token_quant_int8
                                ref, s = per_token_quant_int8(gate(attn_out, gate_score))
                                if not data.equal(ref) or not scale.equal(s):
                                    raise RuntimeError("HY4 K5 gate72 mismatch")
                                self._gate72_checked = attn_out.shape[0]
                                from vllm.logger import init_logger
                                init_logger(__name__).info_once("HY4 K5 gate72 verified")
                        attn_out = QuantizedActivation(
                            data, scale, attn_out.dtype, attn_out.shape, kInt8DynamicTokenSym
                        )
                    else:
                        attn_out = gate(attn_out, gate_score)''')
update(rel,updated)
Path('hybrid72.patch').write_text(''.join(patch))
