"""Sampling helpers for converting logits into token ids."""

import torch
from torch import nn


class Sampler(nn.Module):
    """Sample output tokens from model logits."""

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
        """Apply temperature scaling and sample with Gumbel-max."""

        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        return probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
