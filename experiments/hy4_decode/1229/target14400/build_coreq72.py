"""Pass dispatch quantization directly to the HY4 shared expert up projection."""
from pathlib import Path
import shutil
root=Path('coreq72')
shutil.copytree('castslots72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/peer6.py'
assert not p.is_symlink()
s=p.read_text().replace('libpeer36.so','libpeer40.so').replace('lib.scatter.argtypes=[P,I,I]+[P]*5','lib.scatter.argtypes=[P,I,I]+[P]*7')
assert 'lib.scatter.argtypes=[P,I,I]+[P]*7' in s
assert s.split('    def dispatch(')[1]==Path('peer36.py').read_text().split('    def dispatch(')[1]
p.write_text(s.split('    def dispatch(')[0]+'    def dispatch('+Path('peer40.py').read_text().split('    def dispatch(')[1])
base=root/'vllm/model_executor'
p=base/'layers/fused_moe/modular_kernel.py'
assert not p.is_symlink()
s=p.read_text()
mark='                        shared_experts.start_hy4_gate(shared_input)'
assert s.count(mark)==1
s=s.replace(mark,'''                        local = getattr(hook, "local_quant", None)
                        if (local is not None and shared_input.shape == (36, 6144)
                                and shared_input.is_contiguous() and hidden_states.is_contiguous()
                                and shared_input.data_ptr() == hidden_states.data_ptr()):
                            proj = shared_experts._layer.gate_up_proj
                            proj._hy4_local_quant = local
                            try:
                                shared_experts.start_hy4_gate(shared_input)
                            finally:
                                proj._hy4_local_quant = None
                        else:
                            shared_experts.start_hy4_gate(shared_input)''')
p.write_text(s)
p=base/'kernels/linear/scaled_mm/triton.py'
assert not p.is_symlink()
s=p.read_text()
mark='''        x_q, x_s, x_zp = ops.scaled_int8_quant(
            x.contiguous(), i_s, i_zp, symmetric=symmetric
        )'''
assert s.count(mark)==1
s=s.replace(mark,'''        local = getattr(layer, "_hy4_local_quant", None)
        if local is not None and symmetric and i_s is None and i_zp is None:
            x_q, x_s = local
            x_zp = None
            assert x_q.shape == x.shape == (36, 6144) and x_s.shape == (36, 1)
            if not torch.cuda.is_current_stream_capturing():
                q, scale, _ = ops.scaled_int8_quant(x.contiguous(), None, None, symmetric=True)
                if not x_q.equal(q) or not x_s.equal(scale):
                    raise RuntimeError("HY4 shared dispatch quantization differs from Adapter q=%d scales=%d" % ((x_q!=q).sum().item(), (x_s!=scale).sum().item()))
                layer._hy4_quant_checked = True
                from vllm.logger import init_logger
                init_logger("vllm.hy4.localq").info_once("HY4 shared dispatch quant verified 36")
            elif not getattr(layer, "_hy4_quant_checked", False):
                raise RuntimeError("HY4 local quantization requires eager verification")
        else:
            x_q, x_s, x_zp = ops.scaled_int8_quant(
                x.contiguous(), i_s, i_zp, symmetric=symmetric
            )''')
p.write_text(s)
