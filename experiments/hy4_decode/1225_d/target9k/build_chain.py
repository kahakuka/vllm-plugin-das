"""Use the existing fused iHC path across adjacent sequence-parallel MoE layers."""
from pathlib import Path
import sys,shutil
src,dst=map(Path,sys.argv[1:])
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
file=dst/'vllm/models/hy_v4/amd/model.py'
text=file.read_text()
old='''        hidden_states = self.hc_attn_layer.prepare_input(hidden_states)
        hidden_states, post_gates, residual = self.hc_attn_layer.pre(hidden_states)
        hidden_states = self.input_layernorm(hidden_states)
'''
new='''        if isinstance(hidden_states, tuple):
            # Previous MoE deferred hc_post. Both layers shard the same rows.
            assert self.sp_in
            pre = self.hc_attn_layer.hc_pre
            hidden_states, post_gates, residual = triton_ihc_post_pre_rms_norm(
                *hidden_states, pre.hc_fn.weight, pre.hc_scale, pre.hc_base,
                self.input_layernorm.weight, pre.magnitude, pre.hc_eps,
                pre.layernorm_epsilon,
            )
        else:
            hidden_states = self.hc_attn_layer.prepare_input(hidden_states)
            hidden_states, post_gates, residual = self.hc_attn_layer.pre(hidden_states)
            hidden_states = self.input_layernorm(hidden_states)
'''
assert text.count(old)==1
text=text.replace(old,new)
end='        hidden_states = self.hc_mlp_layer.post(hidden_states, residual, post_gates)'
assert text.count(end)==1
text=text.replace(end,'''        if getattr(self, "sp_out", False) and can_fuse_ihc_post_pre_rms_norm:
            return (hidden_states, residual, post_gates), None
'''+end)
compile(text,str(file),'exec')
file.write_text(text)
