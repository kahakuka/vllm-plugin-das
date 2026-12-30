"""Fuse BF16 SiLU and the shared expert down projection's input quantization."""
from pathlib import Path
import shutil
import sys

base=sys.argv[1]
assert base in ('slots72','castslots72','localq72')
cases=[]
for line in Path('logs/check_act36.log').read_text().splitlines():
    if line.startswith('verified act36 '):
        fields=line.split()
        cases.append((float(fields[-1])/float(fields[-2]),int(fields[2])))
ratio,mode=min(cases)
assert ratio<.95
root=Path('act72')
shutil.copytree(base,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile('act36.py',root/'hcu_vllm_das/act36.py')
p=root/'vllm/model_executor/layers/fused_moe/runner/shared_experts.py'
assert not p.is_symlink()
s=p.read_text()
a='            self._output[self._output_idx], _ = self._layer.down_proj(self._layer.act_fn(gate))'
assert s.count(a)==1
s=s.replace(a,'            self._output[self._output_idx] = self._hy4_down(gate)')
a='    def start_hy4_gate(self, x):'
assert s.count(a)==1
s=s.replace(a,'''    def _hy4_down(self, gate):
        layer = self._layer
        down = layer.down_proj
        kernel = getattr(getattr(down, "scheme", None), "kernel", None)
        if (gate.shape == (36, 4096) and gate.dtype == torch.bfloat16
                and gate.is_contiguous() and down.bias is None
                and type(kernel).__name__ == "TritonInt8ScaledMMLinearKernel"):
            from hcu_vllm_das.act36 import run
            from vllm import _custom_ops as ops
            w, scale, i_s, i_zp, adj = kernel._get_layer_params(down)
            if i_s is None and i_zp is None and adj is None:
                q, s = run(gate, MODE)
                y = torch.ops.vllm.int8_scaled_mm_func(q, w, s, scale, gate.dtype, None)
                if not torch.cuda.is_current_stream_capturing():
                    x = layer.act_fn(gate)
                    ref_q, ref_s, _ = ops.scaled_int8_quant(x, None, None, symmetric=True)
                    if not q.equal(ref_q) or not s.equal(ref_s) or not y.equal(down(x)[0]):
                        raise RuntimeError("HY4 fused activation mismatch")
                    self._act_verified = True
                    logger.info_once("HY4 fused activation verified 36")
                elif not getattr(self, "_act_verified", False):
                    raise RuntimeError("HY4 fused activation requires eager verification")
                else:
                    logger.info_once("HY4 fused activation captured 36")
                return y
        return down(layer.act_fn(gate))[0]

'''.replace('MODE',str(mode))+a)
compile(s,str(p),'exec')
p.write_text(s)
print('act72',base,mode,ratio)
