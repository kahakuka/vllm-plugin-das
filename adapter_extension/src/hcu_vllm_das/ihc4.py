# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Triton iHC kernels for HY V4.

This module is intentionally separate from the CUDA implementation.  The
kernels use fp32 reductions and fixed launch shapes that are suitable for
HIP/Triton graph capture.
"""

import torch

import triton
import triton.language as tl

_BLOCK_K = 1024
_BLOCK_D = 2048


@triton.jit
def _ihc_post_pre_rms_norm_stage1(
    x_ptr,
    residual_ptr,
    attn_post_ptr,
    weight_ptr,
    partial_ptr,
    y_ptr,
    K_TOTAL: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
    TOKEN_FIRST: tl.constexpr,
    GROUP: tl.constexpr,
):
    token_base = tl.program_id(0 if TOKEN_FIRST else 1) * GROUP
    split_idx = tl.program_id(1 if TOKEN_FIRST else 0)
    hc_idx = tl.arange(0, HC_POW2)
    hc_mask = hc_idx < HC_MULT
    tl.static_assert(HIDDEN_SIZE == 6144 and BLOCK_K == 1024 and HC_MULT == 4)
    cols = tl.arange(0, BLOCK_K)
    offsets = split_idx * BLOCK_K + cols
    channel = split_idx // 6
    hidden = (split_idx % 6) * BLOCK_K + cols
    all_gates = tl.arange(0, 8)
    weights = tl.load(weight_ptr + all_gates[:, None] * K_TOTAL + offsets[None, :])
    for token in tl.static_range(GROUP):
        token_idx = token_base + token
        gates = tl.load(attn_post_ptr + token_idx * HC_MULT + channel).to(tl.float32)
        x = tl.load(x_ptr + token_idx * HIDDEN_SIZE + hidden).to(tl.float32)
        residual = tl.load(residual_ptr + token_idx * K_TOTAL + offsets).to(tl.float32)
        y = gates * x + residual
        y = y.to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + token_idx * K_TOTAL + offsets, y)
        y = y.to(tl.float32)

        mixes = tl.sum(weights * y[None, :], axis=1)
        pre_mix, post_mix = tl.split(tl.trans(tl.reshape(mixes, (2, 4))))
        partial = partial_ptr + (token_idx * NUM_SPLITS + split_idx) * PARTIAL_STRIDE
        tl.store(partial, tl.sum(y * y, axis=0))
        tl.store(partial + 1 + hc_idx, pre_mix, mask=hc_mask)
        tl.store(partial + 1 + HC_POW2 + hc_idx, post_mix, mask=hc_mask)


@triton.jit
def _ihc_post_pre_rms_norm_stage2(
    y_ptr,
    partial_ptr,
    scale_ptr,
    base_ptr,
    norm_weight_ptr,
    output_ptr,
    post_ptr,
    HIDDEN_SIZE: tl.constexpr,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_HIDDEN_BLOCKS: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    PRELOAD: tl.constexpr,
    VECTOR: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    hc_idx = tl.arange(0, HC_POW2)
    hc_mask = hc_idx < HC_MULT
    partial_row = partial_ptr + token_idx * NUM_SPLITS * PARTIAL_STRIDE
    y_row = y_ptr + token_idx * K_TOTAL
    tl.static_assert(NUM_SPLITS == 24 and HIDDEN_SIZE == 3 * BLOCK_D)
    norms = ()
    for j in tl.static_range(3):
        norms += (tl.load(norm_weight_ptr + j * BLOCK_D + tl.arange(0, BLOCK_D)),)
    if VECTOR:
        sum_squares = tl.zeros((), dtype=tl.float32)
        gates = tl.zeros((8,), dtype=tl.float32)
        for block in tl.static_range(3):
            ptr = partial_row + block * 8 * PARTIAL_STRIDE
            offsets = tl.arange(0, 8)[:, None] * PARTIAL_STRIDE + 1 + tl.arange(0, 8)[None, :]
            values = tl.load(ptr + offsets)
            seq = tl.trans(tl.reshape(values, (2, 2, 2, 8)), 3, 2, 1, 0)
            a, b = tl.split(seq)
            aa, ab = tl.split(a)
            ba, bb = tl.split(b)
            g0, g1 = tl.split(aa)
            g2, g3 = tl.split(ab)
            g4, g5 = tl.split(ba)
            g6, g7 = tl.split(bb)
            gates = gates + g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7
            for i in tl.static_range(8):
                sum_squares += tl.load(ptr + i * PARTIAL_STRIDE)
        pre_mix, post_mix = tl.split(tl.trans(tl.reshape(gates, (2, 4))))
    else:
        sum_squares = tl.zeros((), dtype=tl.float32)
        pre_mix = tl.zeros((HC_POW2,), dtype=tl.float32)
        post_mix = tl.zeros((HC_POW2,), dtype=tl.float32)
        for split_idx in tl.static_range(NUM_SPLITS):
            partial = partial_row + split_idx * PARTIAL_STRIDE
            sum_squares += tl.load(partial)
            pre_mix += tl.load(partial + 1 + hc_idx, mask=hc_mask, other=0.0)
            post_mix += tl.load(partial + 1 + HC_POW2 + hc_idx, mask=hc_mask, other=0.0)

    early = ()
    for block in tl.static_range(PRELOAD):
        idx = block * BLOCK_D + tl.arange(0, BLOCK_D)
        for c in tl.static_range(4):
            early += (tl.load(y_row + c * HIDDEN_SIZE + idx),)
    reciprocal_rms = tl.rsqrt(sum_squares / K_TOTAL + NORM_EPS)
    pre_scale = tl.load(scale_ptr)
    post_scale = tl.load(scale_ptr + 1)
    pre_base = tl.load(base_ptr + hc_idx, mask=hc_mask, other=0.0)
    post_base = tl.load(base_ptr + HC_MULT + hc_idx, mask=hc_mask, other=0.0)
    pre = tl.sigmoid(pre_mix * reciprocal_rms * pre_scale + pre_base) + HC_EPS
    post = (
        MAGNITUDE * tl.sigmoid(post_mix * reciprocal_rms * post_scale + post_base)
        + HC_EPS
    )
    tl.store(post_ptr + token_idx * HC_MULT + hc_idx, post, mask=hc_mask)

    y_row = y_ptr + token_idx * K_TOTAL
    saved = ()
    output_sum_squares = tl.zeros((), dtype=tl.float32)
    for hidden_block_idx in tl.static_range(NUM_HIDDEN_BLOCKS):
        offsets = hidden_block_idx * BLOCK_D + tl.arange(0, BLOCK_D)
        hidden_mask = offsets < HIDDEN_SIZE
        output = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for channel_idx in tl.static_range(HC_MULT):
            if hidden_block_idx < PRELOAD:
                val = early[hidden_block_idx * 4 + channel_idx]
            else:
                val = tl.load(y_row + channel_idx * HIDDEN_SIZE + offsets)
            channel = val.to(tl.float32)
            gate = tl.sum(tl.where(hc_idx == channel_idx, pre, 0.0), axis=0)
            output += gate * channel
        output = output.to(output_ptr.dtype.element_ty).to(tl.float32)
        saved += (output,)
        output_sum_squares += tl.sum(
            tl.where(hidden_mask, output * output, 0.0), axis=0
        )

    reciprocal_rms = tl.rsqrt(output_sum_squares / HIDDEN_SIZE + NORM_EPS)
    for hidden_block_idx in tl.static_range(NUM_HIDDEN_BLOCKS):
        offsets = hidden_block_idx * BLOCK_D + tl.arange(0, BLOCK_D)
        hidden_mask = offsets < HIDDEN_SIZE
        output = saved[hidden_block_idx]
        norm_weight = norms[hidden_block_idx].to(tl.float32)
        tl.store(
            output_ptr + token_idx * HIDDEN_SIZE + offsets,
            (output * reciprocal_rms * norm_weight).to(output_ptr.dtype.element_ty),
            mask=hidden_mask,
        )


def triton_ihc_post_pre_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    attn_post: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_weight: torch.Tensor,
    magnitude: float,
    hc_eps: float,
    norm_eps: float,
    token_first=True,
    warps=4,
    stride=9,
    group=1,
    preload=0,
    vector=False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 and residual.dim() == 3 and attn_post.dim() == 2
    assert x.is_cuda and residual.is_cuda and attn_post.is_cuda
    assert weight.is_cuda and scale.is_cuda and base.is_cuda
    assert norm_weight.is_cuda
    assert all(
        tensor.device == x.device
        for tensor in (residual, attn_post, weight, scale, base, norm_weight)
    )
    assert x.dtype in (torch.float16, torch.bfloat16)
    assert residual.dtype == x.dtype and attn_post.dtype == torch.float32
    assert weight.dtype == torch.float32 and scale.dtype == torch.float32
    assert base.dtype == torch.float32
    x, residual, attn_post = (
        x.contiguous(),
        residual.contiguous(),
        attn_post.contiguous(),
    )
    weight, scale, base = (
        weight.contiguous(),
        scale.contiguous(),
        base.contiguous(),
    )
    # Normal serving makes this loaded parameter contiguous in the post-load
    # hook; keep this guard for direct callers and alternate loading paths.
    norm_weight = norm_weight.contiguous()
    num_tokens, hidden_size = x.shape
    hc_mult = residual.shape[1]
    k_total = hc_mult * hidden_size
    assert residual.shape == (num_tokens, hc_mult, hidden_size)
    assert attn_post.shape == (num_tokens, hc_mult)
    assert weight.shape == (2 * hc_mult, k_total)
    assert scale.shape == (2,) and base.shape == (2 * hc_mult,)
    assert norm_weight.shape == (hidden_size,)
    if num_tokens == 0:
        return (
            torch.empty((0, hidden_size), dtype=x.dtype, device=x.device),
            torch.empty((0, hc_mult), dtype=torch.float32, device=x.device),
            torch.empty_like(residual),
        )

    output = torch.empty((num_tokens, hidden_size), dtype=x.dtype, device=x.device)
    post = torch.empty((num_tokens, hc_mult), dtype=torch.float32, device=x.device)
    y = torch.empty_like(residual)
    hc_pow2 = triton.next_power_of_2(hc_mult)
    num_splits = triton.cdiv(k_total, _BLOCK_K)
    num_hidden_blocks = triton.cdiv(hidden_size, _BLOCK_D)
    assert num_tokens % group == 0
    partial_stride = stride
    partial = torch.empty(
        (num_tokens, num_splits, partial_stride),
        dtype=torch.float32,
        device=x.device,
    )
    _ihc_post_pre_rms_norm_stage1[(num_tokens//group, num_splits) if token_first else (num_splits, num_tokens//group)](
        x,
        residual,
        attn_post,
        weight,
        partial,
        y,
        K_TOTAL=k_total,
        HIDDEN_SIZE=hidden_size,
        HC_MULT=hc_mult,
        HC_POW2=hc_pow2,
        NUM_SPLITS=num_splits,
        BLOCK_K=_BLOCK_K,
        PARTIAL_STRIDE=partial_stride,
        TOKEN_FIRST=token_first,
        GROUP=group,
        num_warps=4,
        max_memory_cluster_dwords=32, enable_fp_fusion=False,
    )
    _ihc_post_pre_rms_norm_stage2[(num_tokens,)](
        y,
        partial,
        scale,
        base,
        norm_weight,
        output,
        post,
        HIDDEN_SIZE=hidden_size,
        K_TOTAL=k_total,
        HC_MULT=hc_mult,
        HC_POW2=hc_pow2,
        NUM_SPLITS=num_splits,
        PARTIAL_STRIDE=partial_stride,
        BLOCK_D=_BLOCK_D,
        NUM_HIDDEN_BLOCKS=num_hidden_blocks,
        MAGNITUDE=magnitude,
        NORM_EPS=norm_eps,
        HC_EPS=hc_eps,
        PRELOAD=preload,
        VECTOR=vector,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return output, post, y
