# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.rope import rope_forward_triton_siso


def apply_indexer_rope(
    states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int, is_neox_style: bool
) -> torch.Tensor:
    """Rotate the leading lanes of either Q or K, preserving the cache layout."""
    if rope_dim == 0:
        return states
    if HAS_TRITON:
        return rope_forward_triton_siso(states, cos, sin, rope_dim=rope_dim, is_neox_style=is_neox_style)

    rotary, tail = states.split([rope_dim, states.shape[-1] - rope_dim], dim=-1)
    rotary = rotary.unsqueeze(2)
    cos = cos.view(-1, 1, 1, rope_dim)
    sin = sin.view(-1, 1, 1, rope_dim)
    if is_neox_style:
        rotary = torch_npu.npu_rotary_mul(rotary, cos, sin)
    else:
        rotary = torch_npu.npu_interleave_rope(rotary, cos, sin)
        # The NPU operator emits split halves. Keep the same interleaved
        # cache layout as the Triton path.
        rotary = torch.stack(rotary.chunk(2, dim=-1), dim=-1).flatten(-2)
    return torch.cat([rotary.squeeze(2), tail], dim=-1)
