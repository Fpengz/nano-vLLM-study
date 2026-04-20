"""Activation layers used by transformer MLP blocks."""

import torch
import torch.nn.functional as F
from torch import nn


class SiluAndMul(nn.Module):
    """Apply SwiGLU-style SiLU gating."""

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SiLU to the first half and multiply by the second half."""

        left, right = x.chunk(2, -1)
        return F.silu(left) * right
