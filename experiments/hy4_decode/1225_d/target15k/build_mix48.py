from pathlib import Path
from difflib import unified_diff
import shutil

src = Path('chain48')
dst = Path('mix48')
shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
rel = 'hcu_vllm_das/models/hy4_standard/attention.py'
file = dst / rel
original = file.read_text()
anchor = '                    attn_out = gate(attn_out, gate_score)'
assert original.count(anchor) == 1
updated = original.replace(anchor, '''                    from vllm.model_executor.layers.fusion.quant_activation import (
                        QuantizedActivation, get_input_quant_key,
                    )
                    from vllm.model_executor.layers.quantization.utils.quant_utils import (
                        kInt8DynamicTokenSym,
                    )
                    if (attn_out.shape == gate_score.shape == (48, 8192)
                            and attn_out.dtype == gate_score.dtype == torch.bfloat16
                            and attn_out.is_contiguous() and gate_score.stride(1) == 1
                            and self.o_proj.input_is_parallel
                            and getattr(self.o_proj, "_hcu_lightop_int8_witness", None)
                            and get_input_quant_key(self.o_proj) == kInt8DynamicTokenSym):
                        from ...gate48 import quant
                        data, scale = quant(attn_out, gate_score, 8)
                        if not getattr(self, "_gate48_checked", False):
                            if torch.cuda.is_current_stream_capturing():
                                from vllm.logger import init_logger
                                init_logger(__name__).info_once("HY4 K5 gate48 captured")
                            else:
                                from lightop.quant import per_token_quant_int8
                                ref, s = per_token_quant_int8(gate(attn_out, gate_score))
                                if not data.equal(ref) or not scale.equal(s):
                                    raise RuntimeError("HY4 K5 gate48 mismatch")
                                self._gate48_checked = True
                                from vllm.logger import init_logger
                                init_logger(__name__).info_once("HY4 K5 gate48 verified")
                        attn_out = QuantizedActivation(
                            data, scale, attn_out.dtype, attn_out.shape, kInt8DynamicTokenSym
                        )
                    else:
                        attn_out = gate(attn_out, gate_score)''')
file.write_text(updated)
Path('mix48.patch').write_text(''.join(unified_diff(
    original.splitlines(True), updated.splitlines(True), 'a/'+rel, 'b/'+rel, n=0)))
shutil.copyfile('gate48.py',dst/'hcu_vllm_das/gate48.py')
