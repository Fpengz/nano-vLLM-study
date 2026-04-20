"""Top-level engine that coordinates scheduling and model execution."""

import atexit
from collections.abc import Sequence as SequenceCollection
from dataclasses import fields
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event
from time import perf_counter
from typing import Any, TypedDict, cast

import torch.multiprocessing as mp
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from nanovllm.config import Config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class RequestOutput(TypedDict):
    """Serialized output for one finished sequence."""

    text: str
    token_ids: list[int]


class LLMEngine:
    """Drive request submission, scheduling, and generation."""

    def __init__(self, model: str, **kwargs: Any) -> None:
        """Initialize worker processes, tokenizer, and scheduler state.

        Args:
            model: Local path to the model directory.
            **kwargs: Additional fields forwarded to :class:`Config`.
        """

        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {key: value for key, value in kwargs.items() if key in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps: list[BaseProcess] = []
        self.events: list[Event] = []
        ctx = mp.get_context("spawn")
        for rank in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, rank, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            config.model,
            use_fast=True,
        )
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self) -> None:
        """Stop worker processes and release runtime resources."""

        self.model_runner.call("exit")
        del self.model_runner
        for process in self.ps:
            process.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> None:
        """Queue one prompt for generation."""

        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        """Execute one scheduler step and return finished outputs."""

        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = cast(list[int], self.model_runner.call("run", seqs, is_prefill))
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self) -> bool:
        """Return whether there are no more queued or running sequences."""

        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: SequenceCollection[str | list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[RequestOutput]:
        """Generate completions for a batch of prompts.

        Args:
            prompts: Prompt strings or pre-tokenized prompt ids.
            sampling_params: One shared configuration or one per prompt.
            use_tqdm: Whether to show a progress bar.

        Returns:
            One serialized output object per prompt.
        """

        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, params in zip(prompts, sampling_params):
            self.add_request(prompt, params)
        outputs: dict[int, list[int]] = {}
        prefill_throughput = 0.0
        decode_throughput = 0.0
        while not self.is_finished():
            start = perf_counter()
            output, num_tokens = self.step()
            elapsed = perf_counter() - start
            if num_tokens > 0:
                prefill_throughput = num_tokens / elapsed
            else:
                decode_throughput = -num_tokens / elapsed
            pbar.set_postfix(
                {
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                }
            )
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        ordered_token_ids = [outputs[seq_id] for seq_id in sorted(outputs)]
        return [
            {
                "text": self.tokenizer.decode(token_ids),
                "token_ids": token_ids,
            }
            for token_ids in ordered_token_ids
        ]
