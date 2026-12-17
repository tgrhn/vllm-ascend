# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer configuration and per-step inputs for MLA device operations."""

from dataclasses import dataclass
from typing import NamedTuple

import torch


class SSMaxParams(NamedTuple):
    """Current step's logical positions and per-head scaling parameters."""

    log_positions: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor

    def apply(self, query: torch.Tensor) -> torch.Tensor:
        # Match SSMaxScaling.forward, including rounding after each operation.
        scale = (
            self.log_positions.to(query.dtype)[:, None, None] * self.weight.to(query.dtype)[:, None]
            + self.bias.to(query.dtype)[:, None]
        )
        return query * scale


@dataclass(frozen=True, slots=True)
class MLAQueryConfig:
    rope_dim: int
    use_rope: bool


@dataclass(frozen=True, slots=True)
class MLAKeyConfig:
    kv_lora_rank: int
    cache_dtype: torch.dtype | int
    mistral_rope: bool = False


@dataclass(frozen=True, slots=True)
class IndexerQueryConfig:
    rope_dim: int
    cache_dtype: torch.dtype | None
    context_parallel: bool
    ssmax_fused: bool
