from pathlib import Path
import shutil
root=Path('tp2idx')
if not root.exists():
    shutil.copytree('tp2',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
def edit(name,*replacements):
    s=(Path('tp2')/name).read_text()
    for a,b in replacements:
        assert s.count(a)==1,(name,a)
        s=s.replace(a,b)
    compile(s,name,'exec')
    (root/name).write_text(s)
edit('hcu_vllm_das/hy4_d576.py',
    ('n, d, reuse = (64,128,False) if q.shape[0]<=12 else (128,64,True)','n, d, reuse = (64,128,True)'),
    ('n, d, 4, reuse, out','n, d, 2, reuse, out'))
edit('vllm/model_executor/layers/sparse_attn_indexer.py',
    ('        seq_lens = decode_metadata.seq_lens[:batch_size]', '''        seq_lens = decode_metadata.seq_lens[:batch_size]
        from vllm.distributed import (get_tensor_model_parallel_rank,
                                      get_tensor_model_parallel_world_size,
                                      tensor_model_parallel_all_gather)
        # TP ranks hold identical indexer Q/K. Shard only uniform, unpadded
        # speculative batches and gather the selected indices before attention.
        shard_index = (not needs_padded_path and not use_fp4_cache
                       and dcp_world_size == 1 and candidate_blocks is None
                       and batch_size >= 2 and batch_size % 2 == 0 and next_n == 4
                       and decode_metadata.indices is None and num_decode_tokens == num_padded_tokens
                       and get_tensor_model_parallel_world_size() == 2 and not current_platform.is_xpu())'''),
    ('            logits = fp8_fp4_paged_mqa_logits(','''            tables = decode_metadata.block_table
            if shard_index:
                assert padded_q_scale is None
                start = get_tensor_model_parallel_rank() * (batch_size // 2)
                block = slice(start, start + batch_size // 2)
                padded_q_quant_cast = padded_q_quant_cast[block]
                seq_lens = seq_lens[block]
                tables = tables[block]
                decode_weights = decode_weights[start * next_n:(start + batch_size // 2) * next_n]
            logits = fp8_fp4_paged_mqa_logits('''),
    ('                seq_lens,\n                decode_metadata.block_table,\n                decode_metadata.schedule_metadata,','                seq_lens,\n                tables,\n                decode_metadata.schedule_metadata,'),
    ('        topk_indices = topk_indices_buffer[:num_padded_tokens, :topk_tokens]','''        topk_indices = topk_indices_buffer[:num_padded_tokens, :topk_tokens]
        if shard_index:
            full_indices = topk_indices
            topk_indices = torch.empty_like(topk_indices[:num_rows])'''),
    ('        if decode_metadata.global_seq_lens is not None:', '''        if shard_index:
            full_indices.copy_(tensor_model_parallel_all_gather(topk_indices, 0))
            topk_indices = full_indices
        if decode_metadata.global_seq_lens is not None:'''))
edit('hcu_vllm_das/quantization/ct_w4a8.py',
    ("        if getattr(p,name) != 1:", """        if (name == 'tensor_parallel_size' and p.tensor_parallel_size == 2
                and p.data_parallel_size == 8 and actual.ep_size == 16 and actual.sp_size == 2
                and p.prefill_context_parallel_size == 1 and actual.all2all_backend == 'deepep_low_latency'):
            continue
        if getattr(p,name) != 1:"""),
    ('actual.ep_size != actual.dp_size*actual.pcp_size:', 'actual.ep_size != actual.dp_size*actual.pcp_size*p.tensor_parallel_size:'))
edit('hcu_vllm_das/models/hy_v4_flash/dfly.py',('head.tp_size == 4','head.tp_size == 2'),('head.num_embeddings == 4 *','head.num_embeddings == 2 *'))
