"""Model loading helpers."""

import os
from glob import glob

import torch
from safetensors import safe_open
from torch import nn


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
    """Load a full tensor directly into a parameter."""

    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str) -> None:
    """Load model weights from safetensor shards in a directory."""

    packed_modules_mapping: dict[str, tuple[str, int | str]] = getattr(
        model,
        "packed_modules_mapping",
        {},
    )
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                for source_name, mapping in packed_modules_mapping.items():
                    if source_name in weight_name:
                        target_name, shard_id = mapping
                        param_name = weight_name.replace(source_name, target_name)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
