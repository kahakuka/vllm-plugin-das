# SPDX-License-Identifier: Apache-2.0
"""Opt-in standard text target Graph admission with a captured local draft.

Core owns capture, dispatch and target DP consensus. This policy does not
change buffers, attention, routing or a producer's eager execution policy.
"""
from ...environment import _flag


def requested(model, parallel):
    """Partial config gate, usable while deriving the speculative config."""
    if not _flag("HCU_VLLM_HY4_STANDARD_DECODE_GRAPH", default=False):
        return False
    from .pd_policy import is_standard_vl_target
    if (model.enforce_eager is not False
            or not is_standard_vl_target(model.hf_config)
            or str(model.dtype) != "torch.bfloat16"
            or getattr(model, "enable_prompt_embeds", False)):
        return False
    mm = model.multimodal_config
    if mm is not None and any(
        mm.get_limit_per_prompt(kind) != 0 for kind in ("image", "video")
    ):
        return False
    expected = {
        "tensor_parallel_size": 2, "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1, "decode_context_parallel_size": 1,
        "data_parallel_size": 8,
    }
    return (
        all(type(getattr(parallel, name, None)) is int
            and getattr(parallel, name) == value for name, value in expected.items())
        and type(parallel.data_parallel_rank) is int
        and 0 <= parallel.data_parallel_rank < 8
        and parallel.enable_expert_parallel
        and parallel.all2all_backend == "deepep_low_latency"
        and not any(getattr(parallel, name, False) for name in (
            "enable_dbo", "enable_eplb", "enable_elastic_ep", "use_ubatching"))
    )


def enabled(config):
    """Complete startup gate; a Graph request outside this scope stays rejected."""
    if not requested(config.model_config, config.parallel_config):
        return False
    compilation = config.compilation_config
    spec = config.speculative_config
    if (
        not config.use_v2_model_runner
        or compilation.mode.name != "NONE"
        or compilation.cudagraph_mode.name != "FULL_AND_PIECEWISE"
        or not _flag("VLLM_USE_BREAKABLE_CUDAGRAPH", default=False)
        or spec is None or spec.method != "dfly"
        or spec.enforce_eager is not False
        or spec.draft_model_config.enforce_eager is not False
        or config.cache_config.cache_dtype not in ("auto", "bfloat16")
        or config.lora_config is not None
        or config.attention_config.hisparse_config is not None
    ):
        return False
    transfer = config.kv_transfer_config
    from .pd_policy import is_decode_bench
    return is_decode_bench(transfer)
