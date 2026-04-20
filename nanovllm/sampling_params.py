"""Sampling configuration used during generation."""

from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    """Parameters that control token sampling."""

    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        """Validate supported sampling behavior."""

        assert self.temperature > 1e-10, "greedy sampling is not permitted"
