# SPDX-License-Identifier: Apache-2.0
"""Owned stock-c440 MLA construction; native forward bodies remain intact."""

from hcu_vllm_das.hy4_decode import ACTIVE
import ast
import hashlib
import inspect
import os
import textwrap
from functools import lru_cache

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
from vllm.models.hy_v4.nvidia import attention as native

from ...hy4_constructor import bind_constructor
from ...hy4_d576_backend import make_attention
from ..hy_v4_flash.dfly_rotary import HYV4StandardRotaryEmbedding

logger = init_logger("vllm.hy4.gated_output")


@lru_cache
def _gate_stream(device):
    stream = torch.cuda.Stream(device=device, priority=-1)
    logger.info_once("HY4 attention gate stream priority %s", stream.priority)
    return stream


def raw_constructor(function):
    while function.__module__ == "vllm.compilation.decorators":
        if "old_init" not in function.__code__.co_freevars:
            raise RuntimeError("HY4 stock compile constructor anchor changed")
        position = function.__code__.co_freevars.index("old_init")
        function = function.__closure__[position].cell_contents
    return function


def verify_stock_anchor(function, digest):
    body = ast.parse(textwrap.dedent(inspect.getsource(raw_constructor(function))))
    actual = hashlib.sha256(
        ast.dump(body.body[0], include_attributes=False).encode()
    ).hexdigest()
    if actual != digest:
        raise RuntimeError(
            f"HY4 reviewed stock Core source changed: {function.__qualname__}"
        )


def bind_stock_constructor(function, digest, substitutions):
    verify_stock_anchor(function, digest)
    return bind_constructor(function, substitutions)


_STOCK_GET_ROPE = native.get_rope
_STOCK_SKIP = native.compute_skip_topk_layers
_STOCK_INDEXER = native.Indexer
_STOCK_ATTENTION = native.HYV4MLAAttention
_STOCK_INIT = _STOCK_ATTENTION.__init__
_STOCK_INDEX_FORWARD = _STOCK_INDEXER.forward
_STOCK_FORWARD = _STOCK_ATTENTION.forward
_STOCK_INDEX_ATTN = _STOCK_ATTENTION._indexer_and_attn
_INIT_DIGEST = "afb6c0e49644fc65ee24bee24aad226fcaec98e852aff79ea0ab64f6b2635e59"
_FORWARD_DIGEST = "a1316a8c8b8be906d2a75ec2d932af468ee8691f5e1e6d8a40a3c8cb6ebdd924"
_INDEX_DIGEST = "6a7fc73e00814b378de2a404aef423fcba9bfdd1ee8e0c58286cca38eea0345e"


def check_stock_attention_anchors():
    if (
        native.HYV4MLAAttention is not _STOCK_ATTENTION
        or _STOCK_ATTENTION.__init__ is not _STOCK_INIT
        or _STOCK_ATTENTION.forward is not _STOCK_FORWARD
        or _STOCK_ATTENTION._indexer_and_attn is not _STOCK_INDEX_ATTN
        or native.Indexer is not _STOCK_INDEXER
        or _STOCK_INDEXER.forward is not _STOCK_INDEX_FORWARD
        or _STOCK_INIT.__globals__["Indexer"] is not _STOCK_INDEXER
        or _STOCK_INIT.__globals__["get_rope"] is not _STOCK_GET_ROPE
        or _STOCK_INIT.__globals__["compute_skip_topk_layers"] is not _STOCK_SKIP
    ):
        raise RuntimeError("HY4 stock attention code/global owner changed")


def standard_rope(*args, **kwargs):
    return HYV4StandardRotaryEmbedding(_STOCK_GET_ROPE(*args, **kwargs))


def standard_skip_topk(config):
    if getattr(config, "dfly_external_topk", False):
        # Every draft layer is a backbone layer (not an MTP layer); stock
        # construction therefore never creates an indexer or its KV cache.
        return set(range(config.num_hidden_layers))
    return _STOCK_SKIP(config)


def _snapshot_indexer_constructor():
    import os
    from hcu_adapter.infra.kill_switch import op_disabled
    from ...environment import custom_ops_enabled

    mode = os.environ.get('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP', '0')
    if mode not in ('0', '1'):
        raise ValueError('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP must be 0 or 1')
    native_init = _STOCK_INDEXER.__init__
    if (mode == '0' or not custom_ops_enabled()
            or op_disabled('hy4_prefill_workspace')):
        return native_init
    from vllm.config import get_current_vllm_config
    from .pd_policy import DIRECT_MOONCAKE_MODULE, is_standard_vl_target

    cfg = get_current_vllm_config()
    model, p = cfg.model_config, cfg.parallel_config
    transfer = cfg.kv_transfer_config
    mm = model.multimodal_config
    if (
        not is_standard_vl_target(model.hf_config)
        or getattr(cfg.speculative_config, "method", None) != "dfly"
        or not cfg.use_v2_model_runner or model.enforce_eager is not True
        or str(model.dtype) != 'torch.bfloat16' or cfg.compilation_config.mode != 0
        or mm is None or any(mm.get_limit_per_prompt(kind) != 0
                            for kind in ('image', 'video'))
        or (transfer is not None and (
            transfer.kv_role != 'kv_producer'
            or transfer.kv_connector != 'MooncakeConnector'
            or transfer.kv_connector_module_path != DIRECT_MOONCAKE_MODULE
        ))
        or (p.tensor_parallel_size, p.pipeline_parallel_size,
            p.prefill_context_parallel_size, p.decode_context_parallel_size,
            p.data_parallel_size) != (1, 1, 16, 1, 1)
        or not p.enable_expert_parallel or p.all2all_backend != 'deepep_high_throughput'
        or any(getattr(p, name, False) for name in (
            'enable_dbo', 'enable_eplb', 'enable_elastic_ep', 'use_ubatching'))
        or cfg.scheduler_config.async_scheduling or cfg.lora_config is not None
        or cfg.attention_config.hisparse_config is not None
        or cfg.cache_config.cache_dtype not in ('auto', 'bfloat16')
    ):
        return native_init
    from ...hy4_indexer_backend import HcuHY4WorkspaceIndexer
    # The indexer's K cache is independently FP8; MLA's BF16 cache is untouched.
    # Reuse the private native constructor/cache binding and metadata builder.
    return HcuHY4WorkspaceIndexer.__init__


class HYV4SnapshotIndexer(_STOCK_INDEXER):
    def __init__(self, *args, **kwargs):
        _snapshot_indexer_constructor()(self, *args, **kwargs)
        self.topk_snapshot = None

    def _prepare_fp8_inputs(self, hidden_states, qr, positions, rotary_emb):
        if (hidden_states.ndim != 2 or hidden_states.shape[0] == 0
                or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda):
            return super().prepare_inputs(hidden_states, qr, positions, rotary_emb)
        from .indexer_fp8_query import pack_query

        query, _ = self.wq_b(qr)
        q_nope, q_pe = query.view(-1, 32, 128).split(64, dim=-1)
        key_weights, _ = self.wk_weights_proj(hidden_states)
        k_nope, k_pe = self.k_norm(key_weights[:, :128]).split(64, dim=-1)
        q_pe, k_pe = rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
        q_fp8, weights = pack_query(q_nope, q_pe, key_weights[:, 128:], self.softmax_scale)
        key = torch.cat((k_nope, k_pe.squeeze(1)), dim=-1)
        logger.info_once("HY4 fused Indexer FP8 query and weight preparation active")
        return hidden_states, q_fp8, key, weights

    def prepare_inputs(self, hidden_states, qr, positions, rotary_emb):
        if not ACTIVE:
            return super().prepare_inputs(hidden_states, qr, positions, rotary_emb)
        x, quant = qr if isinstance(qr, tuple) else (qr, None)
        rows = x.size(0)
        group = {90: 2, 84: 2, 78: 2, 72: 2, 60: 4, 54: 4, 66: 8, 48: 8}.get(rows)
        rotary = getattr(rotary_emb, "rotary", None)
        original = super().prepare_inputs
        if not (group and quant is not None and x.dtype == torch.bfloat16 and x.is_cuda
                and (self.n_head, self.head_dim, self.rope_dim) == (32, 128, 64)
                and self.scale_fmt == "ue8m0" and self.quant_block_size == 128
                and self.softmax_scale == 128 ** -0.5 and positions.shape == (3, rows)
                and getattr(rotary, "mrope_interleaved", False)
                and tuple(rotary.mrope_section) == (12, 10, 10)
                and rotary.head_size == rotary.rotary_dim == 64 and not rotary.is_neox_style
                and getattr(self.wq_b, "_hcu_lightop_int8_witness", None)
                and get_input_quant_key(self.wq_b) == kInt8DynamicTokenSym):
            return original(hidden_states, x, positions, rotary_emb)
        verified = getattr(self, "_index_verified", ())
        if rows not in verified and torch.cuda.is_current_stream_capturing():
            return original(hidden_states, x, positions, rotary_emb)
        from ...index_rotate import run
        q = (quant if isinstance(quant, torch.Tensor) else self.wq_b(quant)[0]).view(rows, 32, 128)
        kw = self.wk_weights_proj(hidden_states)[0]
        k = self.k_norm(kw[:, :128])
        cache = rotary._match_cos_sin_cache_dtype(q)
        assert q.dtype == k.dtype == cache.dtype == torch.bfloat16
        assert q.stride() in ((4096, 128, 1), (12288, 128, 1)) and k.is_contiguous() and kw.shape == (rows, 160)
        assert kw.stride(1) == 1 and cache.shape[1:] == (64,) and cache.is_contiguous()
        if rows in (72, 78, 84, 90) and kw.stride(0) == 160:
            from ...index_rotate import fused
            result = fused(q, k, kw[:, 128:], positions, cache, 8, 4)
        else:
            result = run(q, k, kw[:, 128:], positions, cache, group)
        if rows not in verified:
            ref = original(hidden_states, x, positions, rotary_emb)[1:]
            if not all(a.dtype == b.dtype and a.shape == b.shape and
                       a.view(torch.uint8).equal(b.view(torch.uint8)) for a,b in zip(ref,result)):
                raise RuntimeError(f"HY4 index rotation mismatch {rows}")
            self._index_verified = (*verified, rows)
            from vllm.logger import init_logger
            init_logger("vllm.hy4.index").info_once(f"HY4 index rotation verified {rows}")
        return (hidden_states, *result)

    def forward(self, hidden_states, qr, positions, rotary_emb):
        result = super().forward(hidden_states, qr, positions, rotary_emb)
        if self.topk_snapshot is not None:
            rows = hidden_states.shape[0]
            if self.topk_indices_buffer is None:
                raise RuntimeError("HY4 producer snapshot has no logical top-k buffer")
            self.topk_snapshot[:rows].copy_(self.topk_indices_buffer[:rows])
        return result


verify_stock_anchor(
    _STOCK_INDEX_ATTN,
    "08a3306474644f2271c986268896b5d8a89cd78963c32bce44e8df9295ca8479",
)
verify_stock_anchor(_STOCK_FORWARD, _FORWARD_DIGEST)
verify_stock_anchor(_STOCK_INDEX_FORWARD, _INDEX_DIGEST)
_BOUND_INIT = bind_stock_constructor(
    _STOCK_INIT,
    _INIT_DIGEST,
    {
        "get_rope": standard_rope,
        "Indexer": HYV4SnapshotIndexer,
        "compute_skip_topk_layers": standard_skip_topk,
        "MLAAttention": make_attention,
    },
)


class HYV4StandardAttention(_STOCK_ATTENTION):
    def __init__(self, *args, **kwargs):
        check_stock_attention_anchors()
        config = kwargs.get("config", args[1] if len(args) > 1 else None)
        if config is None:
            raise ValueError("Standard HY4 attention requires its real config")
        self.external_topk = bool(getattr(config, "dfly_external_topk", False))
        if self.external_topk:
            layer = kwargs.get("layer_idx", 0)
            prefix = kwargs.get("prefix", "")
            if (
                not 0 <= layer < config.num_hidden_layers
                or int(prefix.split(".")[-2]) != layer
            ):
                raise ValueError(
                    "External-topk draft must use a valid backbone layer id"
                )
        _BOUND_INIT(self, *args, **kwargs)
        self._topk_snapshot = None
        if self.external_topk and (self.indexer is not None or self.create_indexer):
            raise RuntimeError("External-topk draft registered an unused indexer")
        self.post_proj_norm = (
            RMSNorm(self.hidden_size, config.rms_norm_eps)
            if getattr(config, "attn_post_proj_norm", False)
            else None
        )
        self._gated_quant_forward = None
        self._shared_query_int8 = None
        self._shared_int8_pending = False
        self._shared_gate_int8 = None
        self._pending_gate = None
        self._gate_overlap = False
        self._reuse_mla_output = False
        if (os.getenv("HCU_VLLM_HY4_GATED_OUTPUT_QUANT") == "1"
                and self.gated_mla and not self.use_hpc_gated_mla
                and self.linear_gate is not None and self.linear_gate.bias is None
                and config.gating_type == "elementwise"):
            from vllm.config import get_current_vllm_config
            from ...hy4_dense_fusion import enabled

            cfg = get_current_vllm_config()
            p = cfg.parallel_config
            if (enabled(cfg) and cfg.kv_transfer_config is None
                    and cfg.model_config.enforce_eager
                    and not cfg.scheduler_config.async_scheduling
                    and (p.tensor_parallel_size, p.pipeline_parallel_size,
                         p.prefill_context_parallel_size, p.decode_context_parallel_size,
                         p.data_parallel_size) == (1, 1, 16, 1, 1)):
                self._gated_quant_forward = bind_constructor(
                    _STOCK_FORWARD, {"hpc_gated_mla_gemm": self._quantize_gated_output})
                self._gate_overlap = os.getenv("HCU_VLLM_HY4_GATE_OVERLAP") == "1"
                self._reuse_mla_output = (not self.external_topk
                    and os.getenv("HCU_VLLM_HY4_REUSE_MLA_OUTPUT") == "1")
                if self._gate_overlap or self._reuse_mla_output:
                    self._indexer_and_attn = self._indexer_and_attn_with_gate
                if not self.external_topk and os.getenv("HCU_VLLM_HY4_STRIDED_MROPE") == "1":
                    from .strided_mrope import StridedMRotaryEmbedding

                    self.rotary_emb = StridedMRotaryEmbedding(self.rotary_emb.rotary)
                    if self.indexer_rope_emb is not None:
                        self.indexer_rope_emb = StridedMRotaryEmbedding(self.indexer_rope_emb.rotary)
                self._shared_int8_pending = (
                    not self.external_topk
                    and os.getenv("HCU_VLLM_HY4_SHARE_QUERY_INT8") == "1"
                )

                indexer = self.indexer
                if (not self.external_topk and indexer is not None
                        and os.getenv("HCU_VLLM_HY4_FUSED_INDEXER_FP8") == "1"
                        and (indexer.n_head, indexer.head_dim, indexer.rope_dim,
                             indexer.quant_block_size, indexer.scale_fmt) == (32, 128, 64, 128, "ue8m0")):
                    indexer.prepare_inputs = indexer._prepare_fp8_inputs

    def _init_shared_int8(self):
        from .shared_query_int8 import SharedQueryInt8

        if (self.is_sparse and not self.skip_topk and self.indexer is not None
                and self.q_b_proj is not None
                and SharedQueryInt8.supports(self.q_b_proj, self.indexer.wq_b)):
            self._shared_query_int8 = SharedQueryInt8(
                self.q_b_proj, self.indexer.wq_b, 2048, "Indexer query")
        if (self.fused_qkv_a_proj is not None and self.linear_gate is not None
                and SharedQueryInt8.supports(self.fused_qkv_a_proj, self.linear_gate)):
            self._shared_gate_int8 = SharedQueryInt8(
                self.fused_qkv_a_proj, self.linear_gate, 6144, "gate")
        self._shared_int8_pending = False

    def _indexer_and_attn_with_gate(self, hidden_states, q_c, positions, q, kv_c_normed, k_pe, out):
        if self._gate_overlap and self.use_hpc_gated_mla and hidden_states.shape[0] >= 1024:
            stream = _gate_stream(hidden_states.device)
            stream.wait_stream(torch.cuda.current_stream(hidden_states.device))
            with torch.cuda.stream(stream):
                hidden_states.record_stream(stream)
                self._pending_gate = self.linear_gate(hidden_states)[0]
            logger.info_once("HY4 attention gate projection on auxiliary stream active")
        if not self._reuse_mla_output or not self.use_hpc_gated_mla:
            return super()._indexer_and_attn(hidden_states, q_c, positions, q, kv_c_normed, k_pe, out)
        if self.indexer is not None and self.is_sparse and not self.skip_topk:
            self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)
        if self.is_sparse:
            self.mla_attn.impl.record_logical_topk_ready()
        result = self.mla_attn(q, kv_c_normed, k_pe, output_shape=out.shape)
        if result.shape == out.shape and result.dtype == out.dtype and result.device == out.device:
            out.set_(result)
            logger.info_once("HY4 reuses attention output storage before gating")
        else:
            out.copy_(result)

    def _quantize_gated_output(self, hidden_states, _weight, attention):
        from .gated_output import quantize_gated_output

        gate = self._pending_gate
        if gate is None:
            gate = self.linear_gate(hidden_states)[0]
        else:
            stream = torch.cuda.current_stream(hidden_states.device)
            stream.wait_stream(_gate_stream(hidden_states.device))
            gate.record_stream(stream)
        quantized = quantize_gated_output(attention, gate)
        if quantized is None:
            return attention * gate.sigmoid()
        logger.info_once("HY4 fused attention output gating and token INT8 quantization active")
        return quantized

    @property
    def topk_snapshot(self):
        return self._topk_snapshot

    @topk_snapshot.setter
    def topk_snapshot(self, value):
        self._topk_snapshot = value
        if self.indexer is not None:
            self.indexer.topk_snapshot = value

    def quantize_tp_shard(self, x, rows):
        if ((not self.skip_topk and rows not in (54, 60, 66, 72, 78, 84, 90)) or not hasattr(self, "_joined_qkv")
                or not self.gated_mla or self.use_hpc_gated_mla
                or rows not in (48,54,60,66,72,78,84,90) or x.shape != (rows//2,6144)
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            return None
        from vllm.distributed import get_tp_group
        tp = get_tp_group()
        if tp.world_size != 2:
            return None
        verified = getattr(self, "_tp_quant_verified", ())
        if rows not in verified and torch.cuda.is_current_stream_capturing():
            return None
        if not self.skip_topk:
            if not hasattr(tp, "_hy4_index_group"):
                from ...tp_index import PeerGroup
                tp._hy4_index_group = PeerGroup(tp.cpu_group)
            full, data, scales = tp._hy4_index_group.exchange(x)
            if rows not in verified:
                from vllm.distributed import tensor_model_parallel_all_gather
                from lightop.quant import per_token_quant_int8
                from vllm.logger import init_logger
                ref = tensor_model_parallel_all_gather(x, 0)
                q, scale = per_token_quant_int8(ref.contiguous())
                if not (full.equal(ref) and data.equal(q) and scales.equal(scale)):
                    raise RuntimeError("HY4 index projection mismatch")
                self._tp_quant_verified = (*verified, rows)
                init_logger("vllm.hy4.tp").info_once(f"HY4 TP2 index verified {rows}")
            return full, data, scales
        if not hasattr(tp, "_hy4_quant_group"):
            from ...tp_quant import PeerGroup
            tp._hy4_quant_group = PeerGroup(tp.cpu_group)
        pair = tp._hy4_quant_group.exchange(x)
        if rows not in verified:
            from vllm.distributed import tensor_model_parallel_all_gather
            from lightop.quant import per_token_quant_int8
            from vllm.logger import init_logger
            full = tensor_model_parallel_all_gather(x, 0)
            ref = per_token_quant_int8(full.contiguous())
            if not all(a.equal(b) for a,b in zip(pair,ref)):
                raise RuntimeError(f"HY4 TP2 quant mismatch {rows}")
            self._tp_quant_verified = (*verified, rows)
            init_logger("vllm.hy4.tp").info_once(f"HY4 TP2 quant verified {rows}")
        return pair

    def forward(self, positions, hidden_states, llama_4_scaling=None, quant_pair=None):
        if self._shared_int8_pending:
            self._init_shared_int8()
        if self._shared_query_int8 is not None:
            self._shared_query_int8.cached = None
        if self._shared_gate_int8 is not None:
            self._shared_gate_int8.cached = None
        if ACTIVE and self.gated_mla and not self.use_hpc_gated_mla and self.linear_gate is not None:
            output = self._joint_gate(positions, hidden_states, llama_4_scaling, quant_pair)
        elif (self._gated_quant_forward is not None and hidden_states.is_contiguous()
                and get_input_quant_key(self.o_proj) == kInt8DynamicTokenSym):
            self.use_hpc_gated_mla = True
            try:
                output = self._gated_quant_forward(self, positions, hidden_states, llama_4_scaling)
            finally:
                self.use_hpc_gated_mla = False
                self._pending_gate = None
                if self._shared_query_int8 is not None:
                    self._shared_query_int8.cached = None
                if self._shared_gate_int8 is not None:
                    self._shared_gate_int8.cached = None
        else:
            output = super().forward(positions, hidden_states, llama_4_scaling)
        return (
            self.post_proj_norm(output) if self.post_proj_norm is not None else output
        )

    def _joint_gate(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
        quant_pair=None,
    ) -> torch.Tensor:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        gate_score = None
        value_gated = False
        kv_c_normed = None
        local_rank = -1
        q_c = None
        index_quant = None
        if self.q_lora_rank is not None:
            assert self.fused_qkv_a_proj is not None
            assert self.q_a_layernorm is not None
            assert self.q_b_proj is not None
            from ...join_proj import project
            qkv_lora, gate_score = project(self, hidden_states, quant_pair)
            q_c, kv_lora = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            from vllm.model_executor.layers.fusion.quant_activation import (
                QuantizedActivation, get_input_quant_key,
            )
            from vllm.model_executor.layers.quantization.utils.quant_utils import (
                kInt8DynamicTokenSym,
            )
            rows = qkv_lora.shape[0]
            if (rows in (48, 54, 60, 66, 72, 78, 84, 90) and qkv_lora.shape == (rows, 2624)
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
                index_quant = q_in
            else:
                q_c = self.q_a_layernorm(q_c)
                q_in = q_c
            if (rows in (54, 60, 66, 72, 78, 84, 90) and index_quant is not None and self.indexer is not None
                    and self.is_sparse and not self.skip_topk and llama_4_scaling is None
                    and BreakableCUDAGraphCapture.current() is None):
                from ...twin_qb import joined
                q, index_quant = joined(self, q_in, q_c)
            else:
                q = None
                if (rows in (72, 78, 84, 90) and index_quant is not None and self.skip_topk
                        and self.is_sparse and llama_4_scaling is None and positions.shape == (3, rows)
                        and self.mla_attn.impl.dcp_world_size == 1
                        and BreakableCUDAGraphCapture.current() is None):
                    from ...twin_qb import local_query
                    q = local_query(self, q_in)
                if q is None:
                    q = self.q_b_proj(q_in)[0]
                else:
                    from vllm.distributed import get_tp_group
                    local_rank = get_tp_group().rank_in_group
        else:
            assert self.q_proj is not None
            assert self.kv_a_proj_with_mqa is not None
            q = self.q_proj(hidden_states)[0]
            kv_lora = self.kv_a_proj_with_mqa(hidden_states)[0]

        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        if kv_c_normed is None:
            kv_c_normed = self.kv_a_layernorm(kv_c)

        q = q.view(-1, self.num_local_heads, self.qk_head_dim)
        # Add a head dim of 1 to k_pe.
        k_pe = k_pe.unsqueeze(1)
        rotary = getattr(self.rotary_emb, "rotary", None)
        rows = q.size(0)
        neox = getattr(rotary, "is_neox_style", None)
        group = {(90, False): 2, (90, True): 2, (84, False): 2, (84, True): 4, (78, False): 2, (78, True): 4, (72, False): 2, (72, True): 4, (48, False): 2, (54, False): 4, (60, False): 2, (66, False): 4, (48, True): 8, (54, True): 8, (60, True): 4, (66, True): 2}.get((rows, neox))
        pending_rope = None
        if (group and positions.shape == (3, rows) and positions.is_cuda
                and rotary.head_size == rotary.rotary_dim == 64
                and getattr(rotary, "mrope_interleaved", False)
                and tuple(rotary.mrope_section) == (12, 10, 10)
                and self.qk_nope_head_dim == 192 and q.shape == (rows, 32, 256)
                and q.stride() in ((8192, 256, 1), (12288, 256, 1)) and k_pe.shape == (rows, 1, 64)
                and k_pe.stride()[-1] == 1 and q.dtype == k_pe.dtype == torch.bfloat16):
            from ...strided_rotary import rotate
            cache = rotary._match_cos_sin_cache_dtype(q)
            assert cache.ndim == 2 and cache.shape[1] == 64 and cache.is_contiguous()
            key = (rows, neox, cache.dtype)
            checked = getattr(self, "_strided_rope_checked", ())
            if key in checked:
                # The non-indexed compact path runs on the current stream. Defer
                # rotation until it can share the TP2 exchange launch.
                if local_rank >= 0:
                    rotate(q[:, :, 192:], k_pe, positions, cache, neox, group, local_rank)
                elif (not neox and cache.dtype == torch.bfloat16 and positions.dtype == torch.long
                        and k_pe.stride(0) % 2 == 0 and self.is_sparse and self.skip_topk
                        and llama_4_scaling is None and BreakableCUDAGraphCapture.current() is None
                        and torch.cuda.is_current_stream_capturing()):
                    pending_rope = (k_pe, positions, cache)
                else:
                    rotate(q[:, :, 192:], k_pe, positions, cache, neox, group)
            elif not torch.cuda.is_current_stream_capturing():
                qr, kr = self.rotary_emb(positions, q[:, :, 192:].clone(), k_pe.clone())
                rotate(q[:, :, 192:], k_pe, positions, cache, neox, group)
                if not (qr.equal(q[:, :, 192:]) and kr.equal(k_pe)):
                    raise RuntimeError("HY4 strided M-RoPE mismatch")
                self._strided_rope_checked = (*checked, key)
                from vllm.logger import init_logger
                init_logger("vllm.hy4.rotary").info_once(f"HY4 strided M-RoPE verified {key}")
            else:
                q[:, :, 192:], k_pe = self.rotary_emb(positions, q[:, :, 192:], k_pe)
        else:
            q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                positions, q[..., self.qk_nope_head_dim :], k_pe
            )

        if llama_4_scaling is not None:
            q *= llama_4_scaling

        output_shape = (
            q.shape[0],
            self.num_local_heads * self.v_head_dim,
        )
        if BreakableCUDAGraphCapture.current() is None:
            pre = None
            indexed = self.indexer is not None and self.is_sparse and not self.skip_topk
            if (self.is_sparse and (indexed or self.skip_topk) and rows in (54, 60, 66, 72, 78, 84, 90)
                    and self.mla_attn.impl.dcp_world_size == 1):
                from vllm.distributed import get_tp_group
                from ...tp_heads import local_indices
                from ...hy4_decode.qpack72 import pack
                tp = get_tp_group()
                peer = getattr(tp, "_hy4_heads", None)
                if peer is not None:
                    layer = self.mla_attn
                    verified = getattr(layer, "_compact_verified", ())
                    compact = (rows in (72, 78, 84, 90) and llama_4_scaling is None
                               and q.shape == (rows, 32, 256) and q.dtype == torch.bfloat16
                               and q.stride() in ((8192, 256, 1), (12288, 256, 1)))
                    direct = (compact and rows in verified and getattr(layer, "_early_verified", False)
                              and getattr(peer, "checked_early", False) and local_indices(rows))
                    check = compact and rows not in verified and not torch.cuda.is_current_stream_capturing()
                    if check and not hasattr(layer, "_compact_weights"):
                        layer._compact_weights = tp.all_gather(layer.W_UK_T.transpose(1, 2), dim=0)
                    current = torch.cuda.current_stream(q.device)
                    side = _gate_stream(q.device) if indexed else current
                    if indexed:
                        side.wait_stream(current)
                    with torch.cuda.stream(side):
                        if direct:
                            from vllm.logger import init_logger
                            init_logger("vllm.hy4.tp").info_once(f"HY4 compact TP2 graph {rows} indexed={indexed}")
                            joined_q = peer.compact_query(q, layer._compact_weights, pending_rope, local_rank >= 0)
                            pending_rope = None
                            pre = joined_q.view(rows, 32, 576)
                        elif indexed or check:
                            pre = pack(q[:, :, :192].transpose(0, 1), layer.W_UK_T, q[:, :, 192:], 64, 128, 4)
                            if pre is not None:
                                joined_q = peer.exchange(pre)
                                if check:
                                    tiles = joined_q.view(rows // 2, 4, 16, 9, 2, 2, 4, 4)
                                    reference = tiles.permute(0, 3, 4, 1, 6, 2, 5, 7)
                                    if not reference.equal(peer.compact_query(q, layer._compact_weights)):
                                        raise RuntimeError("HY4 compact TP2 query mismatch")
                                    layer._compact_verified = (*verified, rows)
                                    from vllm.logger import init_logger
                                    init_logger("vllm.hy4.tp").info_once(f"HY4 compact TP2 query verified {rows} indexed={indexed}")
            if local_rank >= 0 and (pre is None or not direct or key not in checked):
                raise RuntimeError("HY4 local Q-B requires compact attention")
            if pending_rope is not None:
                rotate(q[:, :, 192:], *pending_rope, neox, group)
            if indexed:
                self.indexer(hidden_states, (q_c, index_quant) if index_quant is not None else q_c, positions, self.indexer_rope_emb)
            if self.is_sparse:
                self.mla_attn.impl.record_logical_topk_ready()
            if indexed and pre is not None:
                current.wait_stream(side)
                pre.record_stream(current)
                joined_q.record_stream(current)
            if pre is not None:
                self.mla_attn._early_q = (q.data_ptr(), pre)
                peer.early = (pre, joined_q)
            layer = self.mla_attn
            layer._value_gated = False
            if (self.gated_mla and not self.use_hpc_gated_mla and self.config.gating_type != "headwise"
                    and rows in (72,78,84,90) and gate_score is not None
                    and gate_score.dtype == torch.bfloat16 and gate_score.shape == (rows,8192)
                    and gate_score.stride() == (10816,1)
                    and (not torch.cuda.is_current_stream_capturing()
                         or rows in getattr(layer, "_value_checked", ()))):
                layer._value_gate = gate_score
            try:
                attn_out = self.mla_attn(q, kv_c_normed, k_pe, output_shape=output_shape)
                value_gated = layer._value_gated
            finally:
                layer._value_gate = None
                if pre is not None:
                    self.mla_attn._early_q = peer.early = None
        else:
            # A breakable graph must keep the output address stable across replays.
            attn_out = torch.empty(
                output_shape, dtype=hidden_states.dtype, device=hidden_states.device
            )
            self._indexer_and_attn(
                hidden_states, q_c, positions, q, kv_c_normed, k_pe, attn_out
            )

        if self.gated_mla and self.linear_gate is not None:
            if self.use_hpc_gated_mla:
                # Projection, sigmoid and the product in one launch. The gate
                # is column-parallel and unbiased, so its local weight shard
                # maps straight onto the local attn_out columns.
                assert hidden_states.is_contiguous() and attn_out.is_contiguous()
                attn_out = native.hpc_gated_mla_gemm(
                    hidden_states,
                    self.linear_gate.weight,
                    attn_out,
                )
            else:
                if gate_score is None:
                    gate_score = self.linear_gate(hidden_states)[0]
                if self.config.gating_type == "headwise":
                    gate_score = gate_score.unsqueeze(-1)
                    attn_out = attn_out.reshape(
                        *attn_out.shape[:-1], -1, self.v_head_dim
                    )
                    attn_out = attn_out * torch.sigmoid(gate_score)
                    attn_out = attn_out.reshape(*attn_out.shape[:-2], -1)
                else:
                    from ...fused_gate import gate
                    from vllm.model_executor.layers.fusion.quant_activation import (
                        QuantizedActivation, get_input_quant_key,
                    )
                    from vllm.model_executor.layers.quantization.utils.quant_utils import (
                        kInt8DynamicTokenSym,
                    )
                    if (attn_out.shape == gate_score.shape == (attn_out.shape[0], 8192)
                            and attn_out.shape[0] in (48, 54, 60, 66, 72, 78, 84, 90)
                            and attn_out.dtype == gate_score.dtype == torch.bfloat16
                            and attn_out.is_contiguous() and gate_score.stride(1) == 1
                            and self.o_proj.input_is_parallel
                            and getattr(self.o_proj, "_hcu_lightop_int8_witness", None)
                            and get_input_quant_key(self.o_proj) == kInt8DynamicTokenSym):
                        from ...gate72 import quant
                        data, scale = quant(attn_out, None if value_gated else gate_score, 8)
                        if getattr(self, "_gate72_checked", None) != attn_out.shape[0]:
                            if torch.cuda.is_current_stream_capturing():
                                from vllm.logger import init_logger
                                init_logger("vllm.hy4.gate").info_once("HY4 K5 gate72 captured")
                            else:
                                from lightop.quant import per_token_quant_int8
                                ref, s = per_token_quant_int8(gate(attn_out, gate_score))
                                if not data.equal(ref) or not scale.equal(s):
                                    raise RuntimeError("HY4 K5 gate72 mismatch")
                                self._gate72_checked = attn_out.shape[0]
                                from vllm.logger import init_logger
                                init_logger("vllm.hy4.gate").info_once("HY4 K5 gate72 verified")
                        attn_out = QuantizedActivation(
                            data, scale, attn_out.dtype, attn_out.shape, kInt8DynamicTokenSym
                        )
                    elif not value_gated:
                        attn_out = gate(attn_out, gate_score)

        out, _ = self.o_proj(attn_out)
        return out
