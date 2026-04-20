"""Layer-normalization primitives used by the model."""

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Root-mean-square normalization with optional residual fusion."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        """Initialize the normalization weights."""

        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def rms_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize one tensor without residual fusion."""

        original_dtype = x.dtype
        x = x.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(variance + self.eps))
        return x.to(original_dtype).mul_(self.weight)

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse residual addition with RMS normalization."""

        original_dtype = x.dtype
        x = x.float().add_(residual.float())
        residual = x.to(original_dtype)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(variance + self.eps))
        return x.to(original_dtype).mul_(self.weight), residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply RMS normalization with or without a residual path."""

        if residual is None:
            return self.rms_forward(x)
        return self.add_rms_forward(x, residual)
