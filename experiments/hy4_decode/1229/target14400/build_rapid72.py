"""Keep the FP32 gate and test active receive rows and pure-text M-RoPE staging."""
from pathlib import Path
import shutil
root=Path("rapid72")
shutil.copytree('jointmm72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/peer6.py'
s=p.read_text()
assert s.count('libpeer20.so')==1 and not p.is_symlink()
p.write_text(s.replace('libpeer20.so','libpeer21.so'))
p=root/'hcu_vllm_das/models/hy4_standard/d576_model_state.py'
assert not p.is_symlink()
s=p.read_text().replace('from vllm.v1.', 'import logging\n\nimport torch\nfrom vllm.v1.')
marker='    def prepare_attn('
assert s.count(marker)==1
s=s.replace(marker,'''    def add_request(self, req_index, new_req_data):
        rope = self.rope_state
        tokens = new_req_data.prefill_token_ids
        if (rope is None or rope.num_dims != 3 or new_req_data.mm_features
                or self.prompt_embeds_state is not None or tokens is None
                or len(tokens) > rope.max_model_len):
            return super().add_request(req_index, new_req_data)

        # HY4 text rows have identical T/H/W indices and zero position delta.
        if not hasattr(self, "_text_positions"):
            self._text_positions = torch.arange(
                rope.max_model_len, dtype=torch.int32, device=rope.device)
            logging.getLogger("vllm").info("HY4 device text positions active")
        rows = self._text_positions[:len(tokens)].expand(3, -1)
        rope.update_prefill_positions(req_index, rows, 0)

'''+marker)
compile(s,str(p),'exec')
p.write_text(s)
