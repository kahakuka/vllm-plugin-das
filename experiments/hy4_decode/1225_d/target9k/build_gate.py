from pathlib import Path
import sys,shutil
src,dst=map(Path,sys.argv[1:])
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile('fused_gate.py',dst/'hcu_vllm_das/fused_gate.py')
file=dst/'hcu_vllm_das/models/hy4_standard/attention.py'
s=file.read_text()
old='''                else:
                    attn_out = attn_out * torch.sigmoid(gate_score)'''
assert s.count(old)==1
s=s.replace(old,'''                else:
                    from ...fused_gate import gate
                    attn_out = gate(attn_out, gate_score)''')
a=s.index('        # Single coarse eager break',s.index('    def _joint_gate'))
b=s.index('        if self.gated_mla',a)
s=s[:a]+'''        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        if BreakableCUDAGraphCapture.current() is None:
            if self.indexer is not None and self.is_sparse and not self.skip_topk:
                self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)
            if self.is_sparse:
                self.mla_attn.impl.record_logical_topk_ready()
            attn_out = self.mla_attn(q, kv_c_normed, k_pe, output_shape=output_shape)
        else:
            # A breakable graph must keep the output address stable across replays.
            attn_out = torch.empty(
                output_shape, dtype=hidden_states.dtype, device=hidden_states.device
            )
            self._indexer_and_attn(
                hidden_states, q_c, positions, q, kv_c_normed, k_pe, attn_out
            )

'''+s[b:]
compile(s,str(file),'exec')
file.write_text(s)
