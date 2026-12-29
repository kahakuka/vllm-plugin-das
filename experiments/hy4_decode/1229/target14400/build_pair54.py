"""Keep normalized query data for the indexer and consume INT8 only on the Q projection."""
from pathlib import Path
from difflib import unified_diff
import shutil

assert 'verified draft' in Path('logs/check_draft.log').read_text()
for m in (48,54,60,66,72):
    assert f'verified pair {m} ' in Path('logs/check_pair.log').read_text()
root=Path('pair54')
shutil.copytree('group54',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
diff=[]
def edit(name,before,after):
    rel='hcu_vllm_das/'+name
    p=root/rel
    old=p.read_text() if p.exists() else ''
    assert not p.is_symlink() and old.count(before)==1
    new=old.replace(before,after)
    compile(new,str(p),'exec')
    p.write_text(new)
    diff.extend(unified_diff(old.splitlines(True),new.splitlines(True),
                             'a/'+rel if old else '/dev/null','b/'+rel,n=0))
for name in ('pair_rms.py','draft_top.py'):
    edit(name,'',Path(name).read_text())
att='models/hy4_standard/attention.py'
edit(att,'        gate_score = None\n        q_c = None','        gate_score = None\n        kv_c_normed = None\n        q_c = None')
edit(att,'''            q_c = self.q_a_layernorm(q_c)
            q = self.q_b_proj(q_c)[0]''','''            from vllm.model_executor.layers.fusion.quant_activation import (
                QuantizedActivation, get_input_quant_key,
            )
            from vllm.model_executor.layers.quantization.utils.quant_utils import (
                kInt8DynamicTokenSym,
            )
            rows = qkv_lora.shape[0]
            if (rows in (48, 54, 60, 66, 72) and qkv_lora.shape == (rows, 2624)
                    and qkv_lora.stride() == (10816, 1) and qkv_lora.dtype == torch.bfloat16
                    and self.q_lora_rank == 2048 and self.kv_lora_rank == 512
                    and self.q_a_layernorm.variance_epsilon == self.kv_a_layernorm.variance_epsilon == 1.e-5
                    and getattr(self.q_b_proj, "_hcu_lightop_int8_witness", None)
                    and get_input_quant_key(self.q_b_proj) == kInt8DynamicTokenSym):
                from ...pair_rms import pair
                q_c, kv_c_normed, data, scale = pair(
                    qkv_lora, self.q_a_layernorm.weight, self.kv_a_layernorm.weight
                )
                if not torch.cuda.is_current_stream_capturing() and getattr(self, "_pair_checked", 0) != rows:
                    from vllm.logger import init_logger
                    from lightop.quant import per_token_quant_int8
                    ref = self.q_a_layernorm(qkv_lora[:, :2048])
                    k_ref = self.kv_a_layernorm(kv_lora[:, :512])
                    d, s = per_token_quant_int8(ref)
                    if not (ref.equal(q_c) and k_ref.equal(kv_c_normed) and d.equal(data) and s.equal(scale)):
                        raise RuntimeError("HY4 pair RMS mismatch")
                    self._pair_checked = rows
                    init_logger("vllm.hy4.pair").info_once(f"HY4 pair verified {rows}")
                q_in = QuantizedActivation(data, scale, q_c.dtype, q_c.shape, kInt8DynamicTokenSym)
            else:
                q_c = self.q_a_layernorm(q_c)
                q_in = q_c
            q = self.q_b_proj(q_in)[0]''')
edit(att,'        kv_c_normed = self.kv_a_layernorm(kv_c)','        if kv_c_normed is None:\n            kv_c_normed = self.kv_a_layernorm(kv_c)')
edit('models/hy_v4_flash/dfly.py','            return reduce_top_tokens(head, hidden_states)','''            m = hidden_states.shape[0]
            if (8 <= m <= 12 and head.num_embeddings_per_partition == 60416
                    and head.shard_indices.num_org_vocab_padding == 0):
                from vllm.distributed import tensor_model_parallel_all_gather
                from ...draft_top import local_pair, top
                logits = processor._apply_head(head, hidden_states, None)
                if (logits.shape == (m, 60416) and logits.is_contiguous()
                        and logits.dtype in (torch.bfloat16, torch.float32)):
                    start = head.shard_indices.org_vocab_start_index
                    pair = local_pair(logits, start, 2048 if m == 8 else 4096)
                    ids = top(tensor_model_parallel_all_gather(pair, dim=-1))
                    if not torch.cuda.is_current_stream_capturing() and getattr(self, "_checked_top", 0) != m:
                        from vllm.logger import init_logger
                        if not ids.equal(reduce_top_tokens(head, hidden_states)):
                            raise RuntimeError("HY4 draft top mismatch")
                        self._checked_top = m
                        init_logger("vllm.hy4.draft").info_once(f"HY4 draft top verified {m}")
                    return ids
            return reduce_top_tokens(head, hidden_states)''')
Path('pair54.patch').write_text(''.join(diff))
