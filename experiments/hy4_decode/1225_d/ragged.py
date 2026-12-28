"""Use the DTK exact top-k on HY4's long-context decode rows."""
from functools import cache
import torch
from lightop.fuse_topk_transform import topk_transform_ragged_v2
from vllm.model_executor.layers.indexer_topk import get_indexer_topk

@cache
def selector(backend):
    base=get_indexer_topk(backend)
    def select(logits, seq_lens, next_n, indices, k, max_seq_len):
        rows,width=logits.shape
        if (k!=2048 or width<2048 or logits.dtype!=torch.float32
                or logits.stride(1)!=1 or logits.stride(0)<width
                or not indices.is_contiguous() or indices.dtype!=torch.int32):
            return base(logits,seq_lens,next_n,indices,k,max_seq_len)
        ends=base._row_ends(seq_lens,next_n,rows).contiguous()
        from vllm.logger import init_logger
        init_logger('vllm.hy4.topk').info_once('HY4 DTK ragged Top2048 active')
        topk_transform_ragged_v2(logits,ends,out_offsets=torch.zeros_like(ends),out_indices=indices)
    return select
