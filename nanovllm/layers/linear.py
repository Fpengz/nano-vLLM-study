"""Linear layers used by the tensor-parallel transformer."""

from typing import cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


def divide(numerator: int, denominator: int) -> int:
    """Return an exact integer division result."""

    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):
    """Base class for tensor-parallel linear layers."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ) -> None:
        """Initialize shared metadata and parameter storage."""

        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the linear layer."""

        raise NotImplementedError


class ReplicatedLinear(LinearBase):
    """Linear layer replicated across ranks."""

    def __init__(self, input_size: int, output_size: int, bias: bool = False) -> None:
        """Initialize a replicated linear projection."""

        super().__init__(input_size, output_size, bias)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        *_: int | str,
    ) -> None:
        """Load the full weight tensor on every rank."""

        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the replicated linear projection."""

        return F.linear(x, self.weight, self.bias)


class ColumnParallelLinear(LinearBase):
    """Linear layer sharded over output channels."""

    def __init__(self, input_size: int, output_size: int, bias: bool = False) -> None:
        """Initialize a column-parallel linear projection."""

        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        *_: int | str,
    ) -> None:
        """Load the output shard owned by the current rank."""

        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        param_data.copy_(loaded_weight.narrow(self.tp_dim, start_idx, shard_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the column-parallel linear projection."""

        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    """Column-parallel linear layer for fused packed projections."""

    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False) -> None:
        """Initialize a merged projection with multiple output shards."""

        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        *extra: int | str,
    ) -> None:
        """Load one packed sub-shard into the current rank's parameters."""

        loaded_shard_id = cast(int, extra[0])
        assert loaded_shard_id is not None
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        param_data.copy_(loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank])


class QKVParallelLinear(ColumnParallelLinear):
    """Packed query/key/value projection with tensor-parallel sharding."""

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ) -> None:
        """Initialize the packed attention projection."""

        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        *extra: int | str,
    ) -> None:
        """Load one Q, K, or V shard into the packed parameter tensor."""

        loaded_shard_id = cast(str, extra[0])
        assert loaded_shard_id is not None
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        param_data.copy_(loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank])


class RowParallelLinear(LinearBase):
    """Linear layer sharded over input channels."""

    def __init__(self, input_size: int, output_size: int, bias: bool = False) -> None:
        """Initialize a row-parallel linear projection."""

        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        *_: int | str,
    ) -> None:
        """Load the current rank's input shard."""

        param_data = param.data
        if param_data.ndim == 1:
            param_data.copy_(loaded_weight)
            return
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        param_data.copy_(loaded_weight.narrow(self.tp_dim, start_idx, shard_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the row-parallel linear projection and reduce outputs."""

        output = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(output)
        return output
