"""Supply the checked rounded FP32 iHC output directly to the transposed router."""
from pathlib import Path
import shutil
root=Path('mergecast72')
shutil.copytree('blend72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile('cast36.py',root/'hcu_vllm_das/cast36.py')
p=root/'vllm/models/hy_v4/amd/model.py'
assert not p.is_symlink()
s=p.read_text()
a='''        if can_fuse_ihc_post_pre_rms_norm:
            hidden_states, post_gates, residual = triton_ihc_post_pre_rms_norm(
                attention_output,'''
assert s.count(a)==1
s=s.replace(a,'''        gate_input = None
        if can_fuse_ihc_post_pre_rms_norm:
            with_gate = (attention_output.shape == (36, 6144)
                         and attention_output.dtype == torch.bfloat16
                         and getattr(self.mlp, "sharded_input", False)
                         and getattr(self.mlp.gate, "_hy4_weight_t", None) is not None)
            fn = triton_ihc_post_pre_rms_norm
            if with_gate:
                from hcu_vllm_das.cast36 import triton_ihc_post_pre_rms_norm as cast
                fn = cast
            outputs = fn(
                attention_output,''')
a='''                self.hc_mlp_layer.hc_pre.layernorm_epsilon,
            )
        else:'''
assert s.count(a)==1
s=s.replace(a,'''                self.hc_mlp_layer.hc_pre.layernorm_epsilon,
                **(dict(token_first=True, warps=4, stride=12, group=2, preload=3) if with_gate else {}),
            )
            hidden_states, post_gates, residual = outputs[:3]
            if with_gate:
                gate_input = outputs[3]
                if not getattr(self, "_checked_cast", False):
                    if torch.cuda.is_current_stream_capturing() or not gate_input.equal(hidden_states.float()):
                        raise RuntimeError("HY4 gate input requires verified eager values")
                    self._checked_cast = True
                    logger.info_once("HY4 rounded FP32 iHC gate verified 36")
        else:''')
a='        hidden_states = self.mlp(hidden_states)\n        if getattr(self, "sp_out", False)'
assert s.count(a)==1
s=s.replace(a,'''        if gate_input is None:
            hidden_states = self.mlp(hidden_states)
        else:
            hidden_states = self.mlp(hidden_states, gate_input=gate_input)
        if getattr(self, "sp_out", False)''')
compile(s,str(p),'exec')
p.write_text(s)
p=root/'vllm/models/hy_v4/nvidia/moe.py'
assert not p.is_symlink()
s=p.read_text()
s=s.replace('def forward(self, hidden_states: torch.Tensor)', 'def forward(self, hidden_states: torch.Tensor, *, gate_input=None)')
assert s.count('gate_input')==1
s=s.replace('router_logits, _ = self.gate(hidden_states)','router_logits, _ = self.gate(hidden_states if gate_input is None else gate_input)')
compile(s,str(p),'exec')
p.write_text(s)
p=root/'vllm/model_executor/layers/fused_moe/router/gate_linear.py'
assert not p.is_symlink()
s=p.read_text()
a='x.shape == (self._hy4_rows, 6144)\n                and x.dtype == torch.bfloat16'
assert s.count(a)==1
s=s.replace(a,a.replace('== torch.bfloat16','in (torch.bfloat16, torch.float32)'))
compile(s,str(p),'exec')
p.write_text(s)
