# SPDX-License-Identifier: Apache-2.0
"""D576 MLS policy and native-sink normalization, without GPU count readback."""
from hcu_vllm_das.hy4_decode import ACTIVE
import os
from contextvars import ContextVar

import torch

selected = ContextVar('hy4_d576_prefill', default=False)


def long_context_prefill(metadata, common, actual=None, *, prefix=None):
    extra = metadata.fp8_extra_metadata
    # 0.33 also feeds resident BF16 caches through this backend. In that case
    # the authoritative phase counts live on the common sparse metadata.
    phase = metadata if extra is None else extra
    if (metadata.fp8_use_mixed_batch or getattr(phase, 'num_decodes', -1) != 0
            or getattr(phase, 'num_prefills', -1) != metadata.num_reqs or metadata.num_reqs == 0
            or metadata.topk_tokens != 2048):
        return False
    if prefix is None:
        prefix = getattr(common, '_num_computed_tokens_cpu', None)
    if (prefix is None or prefix.device.type != 'cpu' or prefix.ndim != 1
            or prefix.numel() < metadata.num_reqs):
        return False
    prefix = prefix[:metadata.num_reqs]
    if actual is not None:
        if (actual.device.type != 'cpu' or actual.ndim != 1
                or actual.dtype not in (torch.int32, torch.int64)
                or actual.numel() != metadata.num_reqs or bool((actual < 0).any())):
            return False
        real = actual > 0
        if not bool(real.any()):
            return False
        prefix = prefix[real]
    return bool((prefix >= 2048).all())


def resident_geometry(q, kv, indices):
    return (
        q.shape[0] > 0 and q.shape[1:] == (32 if ACTIVE else 64, 576)
        and kv.shape[1:] == (1, 576) and kv.shape[0] >= 2048
        and indices.shape[-1] == 2048
        and q.dtype == kv.dtype == torch.bfloat16 and indices.dtype == torch.int32
        and q.stride(-1) == kv.stride(-1) == indices.stride(-1) == 1
        and min(q.stride(0), q.stride(1), indices.stride(0)) > 0
        and 0 < kv.stride(0) < 8192
    )


def resident_d576_with_sink(q, kv, indices, scale, sink, lengths):
    from flash_mla import flash_mla_sparse_fwd

    if lengths is not None:
        columns = torch.arange(indices.shape[-1], device=q.device, dtype=torch.int32)
        indices = indices.masked_fill(columns >= lengths.view(-1, 1, 1), -1)
    # The native kernel already applies the sink denominator to output.
    output, maximum, lse = flash_mla_sparse_fwd(q, kv, indices, scale, 512, attn_sink=sink)
    lse = lse.masked_fill(torch.isneginf(maximum), -torch.inf)
    if sink is not None:
        lse = torch.logaddexp(lse, sink)
    return output, maximum, lse


def sparse_entry(fallback):
    def sparse(q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None, out=None, *, output_only=False):
        if (ACTIVE and not selected.get() and d_v == 512 and q.shape[0] <= 90
                and resident_geometry(q, kv, indices)
                and (out is None or out.is_contiguous() and out.shape == (q.shape[0], 32, 512))):
            from .block_mla import fused
            from vllm.logger import init_logger
            init_logger(f'vllm.{__name__}').info_once('HY4 block D576 decode active')
            counts = None
            if (q.shape[0] in (48, 54, 60, 66, 72, 78, 84, 90) and topk_length is not None
                    and topk_length.numel() == q.shape[0] and topk_length.is_contiguous()
                    and topk_length.dtype in (torch.int32, torch.int64)):
                counts = topk_length
                init_logger(f'vllm.{__name__}').info_once('HY4 K5 mask active')
            elif topk_length is not None:
                cols = torch.arange(2048, device=q.device, dtype=torch.int32)
                indices = indices.masked_fill(cols >= topk_length.view(-1, 1, 1), -1)
            n, d, reuse = (64,64,True)
            if q.shape[0] in (48, 54, 60, 66, 72, 78, 84, 90):
                d = 128
                init_logger(f'vllm.{__name__}').info_once('HY4 K5 D576 width128 active')
            if (q.shape[0] in (54, 60, 66, 72, 78, 84, 90) and q.is_contiguous()
                    and (attn_sink is None or attn_sink.shape == (32,) and attn_sink.is_contiguous())
                    and indices.shape == (q.shape[0],1,2048) and counts is not None
                    and (out is None or out.dtype == q.dtype and out.device == q.device)):
                from vllm.distributed import get_tp_group
                tp = get_tp_group()
                peer = getattr(tp, "_hy4_heads", None)
                capturing = torch.cuda.is_current_stream_capturing()
                if tp.world_size == 2 and peer is None and not capturing:
                    from .tp_heads import PeerGroup
                    peer = PeerGroup(tp.cpu_group)
                    peer.sinks = {}
                    tp._hy4_heads = peer
                if peer is not None:
                    key = (attn_sink, q.shape[0])
                    if key not in peer.sinks and not capturing:
                        full = None if attn_sink is None else tp.all_gather(attn_sink, dim=0)
                        reference = fused(q, kv, indices, sm_scale, attn_sink, n, d, 2, reuse, None, counts)
                        test = peer.run(q, kv, indices, sm_scale, counts, sink=full)
                        if not all(x.equal(y) for x, y in zip(test, reference)):
                            raise RuntimeError("HY4 TP2 heads verification failed")
                        if output_only:
                            only = peer.run(q, kv, indices, sm_scale, counts, sink=full, output_only=True, verify_direct=True)
                            if not only[0].equal(reference[0]):
                                raise RuntimeError("HY4 output-only attention mismatch")
                            init_logger(f'vllm.{__name__}').info_once("HY4 output-only attention verified with direct TP2 merge")
                        peer.sinks[key] = full
                        init_logger(f'vllm.{__name__}').info_once(f"HY4 TP2 heads {q.shape[0]} verified tp_heads 8")
                    if key in peer.sinks:
                        if capturing:
                            init_logger(f'vllm.{__name__}').info_once(f"HY4 TP2 graph sink={attn_sink is not None}")
                        return peer.run(q, kv, indices, sm_scale, counts, out, peer.sinks[key], output_only)
            return fused(q, kv, indices, sm_scale, attn_sink, n, d, 2, reuse, out, counts)
        if (not ACTIVE and not selected.get()) or d_v != 512 or not resident_geometry(q, kv, indices):
            return fallback(q, kv, indices, sm_scale, d_v, attn_sink, topk_length, out)
        output, maximum, lse = resident_d576_with_sink(q, kv, indices, sm_scale, attn_sink, topk_length)
        if out is not None:
            out.copy_(output)
            output = out
        from vllm.logger import init_logger
        init_logger(f'vllm.{__name__}').info_once('HY4 D576 MLS consumed flat BF16 KV with native sink')
        return output, maximum, lse
    return sparse


class PCPMetadata:
    """Publish the partitioner's exact host prefix/occupancy via Core's seam."""

    def __init__(self, batch, delegate=None):
        self.prefix = torch.from_numpy(batch.num_computed_tokens_np.copy())
        self.actual = torch.from_numpy(batch.num_scheduled_tokens.copy())
        self.delegate = delegate

    def get_extra_common_attn_kwargs(self, group, num_reqs):
        values = {} if self.delegate is None else dict(self.delegate.get_extra_common_attn_kwargs(group, num_reqs))
        return values

    def get_extra_attn_kwargs(self, builder, num_reqs):
        values = {} if self.delegate is None else dict(self.delegate.get_extra_attn_kwargs(builder, num_reqs))
        if getattr(builder, 'supports_pcp_actual_tokens', False):
            values['pcp_actual_tokens_cpu'] = self.actual[:num_reqs]
        if getattr(builder, 'supports_pcp_num_computed_tokens', False):
            values['pcp_num_computed_tokens_cpu'] = self.prefix[:num_reqs]
        return values


def enabled():
    return os.getenv('VLLM_HCU_HYV4_D576_MLS', '1') == '1'
