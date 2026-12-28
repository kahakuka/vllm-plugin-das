from pathlib import Path
import sys, shutil
src,root=map(Path,sys.argv[1:3])
shutil.copytree(src,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
def edit(name,*replacements):
    s=(src/name).read_text()
    for a,b in replacements:
        assert s.count(a)==1,(name,a)
        s=s.replace(a,b)
    compile(s,name,'exec')
    (root/name).write_text(s)
edit('hcu_vllm_das/models/hy4_standard/model.py',
('        self.dfly_enabled = (','''        if vllm_config.parallel_config.tensor_parallel_size == 2 and self.enable_ihc:
            from vllm.distributed import get_tensor_model_parallel_rank
            for i, layer in enumerate(self.layers):
                if layer.block_type != "moe":
                    continue
                assert layer.self_attn.o_proj.tp_size == 2 and layer.self_attn.o_proj.reduce_results
                layer.self_attn.o_proj.reduce_results = False
                layer.sp_rank = get_tensor_model_parallel_rank()
                layer.sp_in = i > 0 and self.layers[i-1].block_type == "moe"
                layer.sp_out = i+1 < len(self.layers) and self.layers[i+1].block_type == "moe"
                layer.mlp.sharded_input = True
        self.dfly_enabled = ('''))
edit('vllm/models/hy_v4/nvidia/moe.py',
('        hidden_states = sequence_parallel_chunk(hidden_states)','''        if not getattr(self, "sharded_input", False):
            hidden_states = sequence_parallel_chunk(hidden_states)'''),
('        return tensor_model_parallel_all_gather(final_hidden_states, 0)', '''        if getattr(self, "sharded_input", False):
            return final_hidden_states.view(orig_shape)
        return tensor_model_parallel_all_gather(final_hidden_states, 0)'''))
edit('vllm/models/hy_v4/amd/model.py',
('        attention_output = self.self_attn(','''        from vllm.distributed import (tensor_model_parallel_all_gather,
                                      tensor_model_parallel_reduce_scatter)
        if getattr(self, "sp_in", False):
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)[:positions.shape[-1]]
        attention_output = self.self_attn('''),
('        can_fuse_ihc_post_pre_rms_norm = (','''        if hasattr(self, "sp_rank"):
            # The two TP ranks own consecutive token ranges between attention blocks.
            rows = attention_output.shape[0]
            if rows % 2:
                attention_output = torch.nn.functional.pad(attention_output, (0, 0, 0, 1))
            attention_output = tensor_model_parallel_reduce_scatter(attention_output, 0)
            if not self.sp_in:
                if rows % 2:
                    residual = torch.cat([residual, torch.zeros_like(residual[:1])])
                    post_gates = torch.cat([post_gates, torch.zeros_like(post_gates[:1])])
                residual = residual.chunk(2, 0)[self.sp_rank]
                post_gates = post_gates.chunk(2, 0)[self.sp_rank]
        can_fuse_ihc_post_pre_rms_norm = ('''),
('        # Under iHC the residual is carried inside hidden_states.', '''        if hasattr(self, "sp_out") and not self.sp_out:
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)[:rows]
        # Under iHC the residual is carried inside hidden_states.'''))
