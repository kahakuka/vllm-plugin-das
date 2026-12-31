# SPDX-License-Identifier: Apache-2.0
"""Persistent HY4 masked activation with the native two BF16 boundaries."""
from hcu_vllm_das.hy4_decode import ACTIVE, EP_SIZE, LOCAL_EXPERTS
import torch
from vllm.triton_utils import tl, triton

from .clamped_int8_triton import _int8_rne, _value


@triton.jit
def _quantize(X, Q, S, COUNTS, T: tl.constexpr, COUNT_STRIDE: tl.constexpr,
              PARALLEL: tl.constexpr = 128):
    if PARALLEL == 48:
        expert = tl.program_id(1)
        row = tl.program_id(0)
    else:
        expert = tl.program_id(0)
        row = tl.program_id(1)
    end = tl.load(COUNTS + expert * COUNT_STRIDE)
    cols = tl.arange(0, 2048)
    # The input spans more than 2**31 elements when T > 32768.
    base = expert.to(tl.int64) * T
    while row < end:
        index = base + row
        offset = index * 4096
        value = _value(tl.load(X + offset + cols),
                       tl.load(X + offset + 2048 + cols))
        amax = tl.maximum(tl.max(tl.abs(value), 0), 1.e-10)
        scale = tl.div_rn(amax, 127.)
        inverse = tl.div_rn(127., amax)
        tl.store(Q + index * 2048 + cols, _int8_rne(value, inverse))
        tl.store(S + index, scale)
        row += PARALLEL


@triton.jit
def _balanced_quantize(X, Q, S, COUNTS, T: tl.constexpr, STRIDE: tl.constexpr,
                       N: tl.constexpr, STRIPE: tl.constexpr, METHOD: tl.constexpr, EXPERTS: tl.constexpr):
    pid = tl.program_id(0)
    experts = tl.arange(0, EXPERTS)
    counts = tl.load(COUNTS + experts * STRIDE)
    if METHOD == 0:
        ends = tl.cumsum(counts, axis=0)
    else:
        ends = tl.sum(tl.where(experts[None, :] <= experts[:, None], counts[None, :], 0), axis=1)
    row = pid
    cols = tl.arange(0, 2048)
    while row < tl.max(ends, axis=0):
        if STRIPE == 0:
            expert = tl.sum((row >= ends).to(tl.int32), axis=0)
            start = tl.max(tl.where(row >= ends, ends, 0), axis=0)
            index = expert * T + row - start
        else:
            start = ends - counts
            index = tl.sum(tl.where((row >= start) & (row < ends), experts * T + row - start, 0), axis=0)
        offset = index * 4096
        value = _value(tl.load(X + offset + cols),
                       tl.load(X + offset + 2048 + cols))
        amax = tl.maximum(tl.max(tl.abs(value), 0), 1.e-10)
        scale = tl.div_rn(amax, 127.)
        inverse = tl.div_rn(127., amax)
        tl.store(Q + index * 2048 + cols, _int8_rne(value, inverse))
        tl.store(S + index, scale)
        row += N


def quantize(value, counts, *, limit):
    """Counts are GPU-owned; callers guarantee each count lies in [0, T]."""
    if (value.ndim != 3 or value.shape[0] != LOCAL_EXPERTS or value.shape[2] != 4096
            or value.dtype != torch.bfloat16 or not value.is_cuda
            or not value.is_contiguous() or limit != 10.):
        raise ValueError('HY4 native activation requires HIP BF16 [E,T,4096], clamp10')
    if (counts.shape != (LOCAL_EXPERTS,) or counts.dtype != torch.int32
            or counts.device != value.device):
        raise ValueError('HY4 native activation requires per-expert device INT32 counts')
    experts, capacity, _ = value.shape
    output = torch.empty((experts, capacity, 2048), device=value.device, dtype=torch.int8)
    scale = torch.empty((experts, capacity, 1), device=value.device, dtype=torch.float32)
    if ACTIVE and capacity in (EP_SIZE * 78, EP_SIZE * 90):
        blocks = 256 if capacity == EP_SIZE * 78 else (320 if EP_SIZE == 8 else 384)
        method = 0 if EP_SIZE == 8 else 1
        _balanced_quantize[(blocks,)](value, output, scale, counts, capacity, counts.stride(0),
                                      blocks, 1, method, experts, num_warps=4, enable_fp_fusion=False)
    elif capacity:
        grid = (48, experts) if ACTIVE else (experts, 128)
        _quantize[grid](value, output, scale, counts, capacity, counts.stride(0),
                                 PARALLEL=48 if ACTIVE else 128, num_warps=4, enable_fp_fusion=False)
    return output, scale
