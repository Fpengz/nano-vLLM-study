"""Sequence state tracked by the scheduler and model runner."""

from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    """Execution state for an in-flight request."""

    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    """Mutable token state for a single prompt/completion pair."""

    block_size = 256
    counter = count()

    def __init__(
        self,
        token_ids: list[int],
        sampling_params: SamplingParams | None = None,
    ) -> None:
        """Initialize sequence state from prompt tokens and sampling parameters."""

        if sampling_params is None:
            sampling_params = SamplingParams()
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0  # tokens that do not need prefill
        self.num_scheduled_tokens = 0
        self.block_table: list[int] = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self) -> int:
        """Return the total number of tracked tokens."""

        return self.num_tokens

    def __getitem__(self, key: int | slice) -> int | list[int]:
        """Return one token or a slice of tokens."""

        return self.token_ids[key]

    @property
    def is_finished(self) -> bool:
        """Whether the sequence has completed generation."""

        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self) -> int:
        """Return the number of generated completion tokens."""

        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self) -> list[int]:
        """Return the original prompt token ids."""

        return self.token_ids[: self.num_prompt_tokens]

    @property
    def completion_token_ids(self) -> list[int]:
        """Return only the generated completion token ids."""

        return self.token_ids[self.num_prompt_tokens :]

    @property
    def num_blocks(self) -> int:
        """Return the number of cache blocks required for this sequence."""

        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self) -> int:
        """Return the number of tokens stored in the final cache block."""

        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i: int) -> list[int]:
        """Return token ids belonging to a single cache block."""

        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    def append_token(self, token_id: int) -> None:
        """Append one generated token to the sequence state."""

        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self) -> tuple[int, int, int, int, list[int], list[int] | int]:
        """Serialize the minimum state needed for multiprocessing handoff."""

        last_state: list[int] | int
        if self.num_completion_tokens == 0 or self.num_cached_tokens < self.num_tokens:
            last_state = self.token_ids
        else:
            last_state = self.last_token
        return (
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_scheduled_tokens,
            self.block_table,
            last_state,
        )

    def __setstate__(
        self,
        state: tuple[int, int, int, int, list[int], list[int] | int],
    ) -> None:
        """Restore state produced by ``__getstate__``."""

        (
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_scheduled_tokens,
            self.block_table,
            last_state,
        ) = state
        self.status = SequenceStatus.WAITING
        self.temperature = 1.0
        self.max_tokens = 0
        self.ignore_eos = False
        self.seq_id = -1
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
