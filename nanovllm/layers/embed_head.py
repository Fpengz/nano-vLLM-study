"""Embedding and LM-head layers with tensor-parallel sharding."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from nanovllm.utils.context import get_context


class VocabParallelEmbedding(nn.Module):
    """Embedding layer sharded across tensor-parallel ranks."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        """Initialize a sharded embedding table."""

        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        """Load the weight shard owned by the current rank."""

        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        param_data.copy_(loaded_weight.narrow(0, start_idx, shard_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed input ids and reduce across ranks when needed."""

        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)
        else:
            mask = None
        output = F.embedding(x, self.weight)
        if self.tp_size > 1:
            assert mask is not None
            output = mask.unsqueeze(1) * output
            dist.all_reduce(output)
        return output


class ParallelLMHead(VocabParallelEmbedding):
    """Tensor-parallel language-model head."""

    def __init__(self, num_embeddings: int, embedding_dim: int, bias: bool = False) -> None:
        """Initialize the sharded LM head."""

        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor | None:
        """Project hidden states to logits, gathering them on rank zero."""

        context = get_context()
        if context.is_prefill:
            assert context.cu_seqlens_q is not None
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        logits = F.linear(x, self.weight)
        if self.tp_size > 1:
            gathered_logits = (
                [torch.empty_like(logits) for _ in range(self.tp_size)]
                if self.tp_rank == 0
                else None
            )
            dist.gather(logits, gathered_logits, 0)
            return torch.cat(gathered_logits, -1) if self.tp_rank == 0 else None
        return logits
