# nano-vllm Repository Map

This map describes the **current working tree** in this workspace.

## 1. Top-Level Execution Path for Text Generation

The main text-generation path is:

1. `example.py` or `bench.py` creates `LLM(...)` and `SamplingParams(...)`.
2. `nanovllm/__init__.py` re-exports `LLM` and `SamplingParams`.
3. `nanovllm/llm.py` exposes `LLM` as a thin alias of `LLMEngine`.
4. `nanovllm/engine/llm_engine.py`
   - builds a `Config`
   - starts tensor-parallel worker processes when needed
   - tokenizes string prompts
   - creates `Sequence` objects
   - drives the generation loop through `generate() -> step()`
5. `nanovllm/engine/scheduler.py`
   - decides whether the next step is prefill or decode
   - chooses which sequences to run
   - handles preemption and completion
6. `nanovllm/engine/model_runner.py`
   - prepares tensors for prefill or decode
   - sets shared attention context
   - runs the model eagerly or through CUDA graphs
   - samples output tokens on rank 0
7. `nanovllm/models/qwen3.py`
   - runs the transformer stack
   - calls the layer primitives in `nanovllm/layers/*`
8. `nanovllm/layers/attention.py`, `linear.py`, `embed_head.py`, `layernorm.py`, `rotary_embedding.py`, `activation.py`
   - perform the core tensor math
9. `nanovllm/layers/sampler.py`
   - converts logits into sampled token ids
10. `nanovllm/engine/llm_engine.py`
    - receives finished token ids
    - decodes them back to text with the tokenizer
    - returns output dicts of the form `{"text": ..., "token_ids": ...}`

## 2. Most Important Files in Reading Order

1. `README.md`
2. `example.py`
3. `nanovllm/llm.py`
4. `nanovllm/engine/llm_engine.py`
5. `nanovllm/config.py`
6. `nanovllm/sampling_params.py`
7. `nanovllm/engine/scheduler.py`
8. `nanovllm/engine/sequence.py`
9. `nanovllm/engine/block_manager.py`
10. `nanovllm/engine/model_runner.py`
11. `nanovllm/models/qwen3.py`
12. `nanovllm/layers/attention.py`
13. `nanovllm/layers/linear.py`
14. `nanovllm/layers/embed_head.py`
15. `nanovllm/layers/layernorm.py`
16. `nanovllm/layers/rotary_embedding.py`
17. `nanovllm/layers/activation.py`
18. `nanovllm/layers/sampler.py`
19. `nanovllm/utils/context.py`
20. `nanovllm/utils/loader.py`
21. `bench.py`

## 3. Main Classes and Functions

- `Config`
  - Validates engine options, loads the Hugging Face model config, and derives runtime limits.
- `SamplingParams`
  - Stores per-request sampling controls like temperature and max output length.
- `LLMEngine`
  - Owns the public generation loop, tokenizer, scheduler, and worker-process lifecycle.
- `Sequence`
  - Tracks prompt tokens, generated tokens, cache state, and scheduling metadata for one request.
- `Scheduler`
  - Chooses which sequences run next and whether the engine is in prefill or decode mode.
- `BlockManager`
  - Allocates KV-cache blocks and reuses blocks for prefix caching.
- `ModelRunner`
  - Runs the model on a rank, prepares tensors, manages CUDA graphs, and samples tokens.
- `Qwen3Attention`
  - Builds the packed QKV projection, rotary embedding, flash attention call, and output projection.
- `Qwen3MLP`
  - Implements the gated feed-forward block.
- `Qwen3DecoderLayer`
  - Combines normalization, self-attention, residual flow, and MLP.
- `Qwen3Model`
  - Runs embeddings plus the stacked decoder layers.
- `Qwen3ForCausalLM`
  - Wraps the backbone and LM head and defines packed-module weight-loading metadata.
- `Attention`
  - Dispatches to flash-attention kernels and writes KV cache entries.
- `ParallelLMHead`
  - Converts hidden states into logits, gathering shards on rank 0.
- `load_model`
  - Loads safetensor weights into the model, including packed projection weights.
- `get_context` / `set_context` / `reset_context`
  - Hold request-local attention metadata used by the attention kernels.

## 4. File Classification

| Category | Files |
|---|---|
| Core logic | `nanovllm/__init__.py`, `nanovllm/llm.py`, `nanovllm/config.py`, `nanovllm/sampling_params.py`, `nanovllm/engine/*`, `nanovllm/models/qwen3.py`, `nanovllm/layers/*` |
| Helpers / examples | `nanovllm/utils/*`, `README.md`, `example.py`, `bench.py` |
| Tests | No test files are present in the current repository state. |

## 5. Suggested Reading Order for a New Contributor

1. Start with `README.md` to understand the project goal, supported model, and expected public API.
2. Read `example.py` to see the user-facing happy path.
3. Read `nanovllm/llm.py` and `nanovllm/engine/llm_engine.py` to understand the public interface and top-level control flow.
4. Read `nanovllm/config.py` and `nanovllm/sampling_params.py` to see what inputs shape execution.
5. Read `nanovllm/engine/scheduler.py`, `sequence.py`, and `block_manager.py` to understand request state, batching, preemption, and prefix caching.
6. Read `nanovllm/engine/model_runner.py` to connect scheduler output to actual tensors, CUDA graphs, and sampling.
7. Read `nanovllm/models/qwen3.py` to see how the model is assembled from layer primitives.
8. Read `nanovllm/layers/attention.py` and `linear.py` next because they explain most of the performance-sensitive tensor-parallel and KV-cache behavior.
9. Read the remaining layer files to fill in normalization, rotary embedding, activation, embedding/head, and sampling details.
10. Finish with `nanovllm/utils/context.py` and `loader.py`, then `bench.py`, so the support plumbing and benchmarking flow land after the main architecture.

## Important File Guide

### `README.md`

- Purpose: Introduces the project, installation path, quick start, and benchmark context.
- Key classes/functions: None; this is repository-level documentation.
- What calls it: Humans reading the repo.
- What it calls: Nothing.
- Whether it is performance-critical: No.
- What concepts it teaches: Project intent, public API shape, expected model download workflow.

### `example.py`

- Purpose: Demonstrates the simplest end-to-end generation flow.
- Key classes/functions: `main`.
- What calls it: A user running the example script directly.
- What it calls: `AutoTokenizer.from_pretrained`, `LLM`, `SamplingParams`, `LLM.generate`.
- Whether it is performance-critical: No.
- What concepts it teaches: Prompt preparation, chat templating, public generation API.

### `nanovllm/llm.py`

- Purpose: Exposes the public `LLM` symbol as the library entrypoint.
- Key classes/functions: `LLM`.
- What calls it: Package imports and user code via `from nanovllm import LLM`.
- What it calls: `LLMEngine`.
- Whether it is performance-critical: No.
- What concepts it teaches: Public API surface and thin-wrapper design.

### `nanovllm/engine/llm_engine.py`

- Purpose: Owns the high-level text-generation loop and runtime orchestration.
- Key classes/functions: `RequestOutput`, `LLMEngine.__init__`, `add_request`, `step`, `generate`, `exit`.
- What calls it: `LLM`, example scripts, benchmark scripts, and user code.
- What it calls: `Config`, `ModelRunner`, `Scheduler`, `Sequence`, `AutoTokenizer`, multiprocessing primitives.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Public API flow, batching loop, worker lifecycle, output decoding.

### `nanovllm/config.py`

- Purpose: Defines engine configuration and loads the Hugging Face config.
- Key classes/functions: `Config`, `Config.__post_init__`.
- What calls it: `LLMEngine`.
- What it calls: `AutoConfig.from_pretrained`, filesystem checks.
- Whether it is performance-critical: No.
- What concepts it teaches: Runtime configuration, derived limits, model metadata loading.

### `nanovllm/sampling_params.py`

- Purpose: Stores per-request sampling options.
- Key classes/functions: `SamplingParams`.
- What calls it: Scripts, `LLMEngine`, `Sequence`.
- What it calls: Dataclass initialization only.
- Whether it is performance-critical: No.
- What concepts it teaches: Sampling controls and request-level generation settings.

### `nanovllm/engine/scheduler.py`

- Purpose: Chooses which sequences run each step and handles prefill vs decode.
- Key classes/functions: `Scheduler`, `schedule`, `postprocess`, `preempt`.
- What calls it: `LLMEngine`.
- What it calls: `BlockManager`, `Sequence`, `SequenceStatus`.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Continuous batching, preemption, request completion, decode scheduling.

### `nanovllm/engine/sequence.py`

- Purpose: Holds mutable request state across the whole generation process.
- Key classes/functions: `SequenceStatus`, `Sequence`, `append_token`, `block`, `__getstate__`, `__setstate__`.
- What calls it: `LLMEngine`, `Scheduler`, `BlockManager`, `ModelRunner`.
- What it calls: `SamplingParams`.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Request state, prompt/completion split, cache bookkeeping, worker serialization.

### `nanovllm/engine/block_manager.py`

- Purpose: Manages KV-cache block allocation and prefix-cache reuse.
- Key classes/functions: `Block`, `BlockManager`, `compute_hash`, `allocate`, `deallocate`, `may_append`.
- What calls it: `Scheduler`.
- What it calls: `Sequence`, `numpy`, `xxhash`.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Prefix caching, block reuse, reference counting, cache append semantics.

### `nanovllm/engine/model_runner.py`

- Purpose: Runs the model on each rank, prepares tensors, manages shared memory, and captures CUDA graphs.
- Key classes/functions: `ModelRunner`, `prepare_prefill`, `prepare_decode`, `run_model`, `run`, `capture_cudagraph`, `allocate_kv_cache`.
- What calls it: `LLMEngine`; worker subprocesses also call `loop`.
- What it calls: `Qwen3ForCausalLM`, `Sampler`, `load_model`, context helpers, PyTorch distributed/CUDA APIs.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Tensor-parallel workers, rank coordination, CUDA graphs, KV-cache sizing, tensor preparation.

### `nanovllm/models/qwen3.py`

- Purpose: Defines the model architecture built from the local layer primitives.
- Key classes/functions: `Qwen3Attention`, `Qwen3MLP`, `Qwen3DecoderLayer`, `Qwen3Model`, `Qwen3ForCausalLM`.
- What calls it: `ModelRunner`.
- What it calls: Layer modules from `nanovllm/layers/*`.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Transformer assembly, tensor parallelism, packed projections, residual flow.

### `nanovllm/layers/attention.py`

- Purpose: Wraps flash-attention kernels and KV-cache writes.
- Key classes/functions: `store_kvcache_kernel`, `store_kvcache`, `Attention`.
- What calls it: `Qwen3Attention`.
- What it calls: Triton, flash-attn kernels, context helpers.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Flash attention integration, KV-cache layout, prefill vs decode attention paths.

### `nanovllm/layers/linear.py`

- Purpose: Implements the tensor-parallel linear layers used throughout the model.
- Key classes/functions: `divide`, `LinearBase`, `ReplicatedLinear`, `ColumnParallelLinear`, `MergedColumnParallelLinear`, `QKVParallelLinear`, `RowParallelLinear`.
- What calls it: `Qwen3Attention`, `Qwen3MLP`.
- What it calls: PyTorch linear ops and distributed collectives.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Tensor-parallel weight sharding, packed weight loading, rank-local projections.

### `nanovllm/layers/embed_head.py`

- Purpose: Provides sharded token embeddings and the final LM head.
- Key classes/functions: `VocabParallelEmbedding`, `ParallelLMHead`.
- What calls it: `Qwen3Model`, `Qwen3ForCausalLM`.
- What it calls: `get_context`, PyTorch embedding/linear ops, distributed collectives.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Vocabulary sharding, last-token selection on prefill, rank-0 logit gathering.

### `nanovllm/layers/layernorm.py`

- Purpose: Implements RMSNorm with an optional fused residual path.
- Key classes/functions: `RMSNorm`, `rms_forward`, `add_rms_forward`.
- What calls it: `Qwen3Attention`, `Qwen3DecoderLayer`, `Qwen3Model`.
- What it calls: PyTorch tensor math.
- Whether it is performance-critical: Yes.
- What concepts it teaches: RMS normalization, residual fusion, compiled tensor primitives.

### `nanovllm/layers/rotary_embedding.py`

- Purpose: Precomputes and applies rotary position embeddings.
- Key classes/functions: `apply_rotary_emb`, `RotaryEmbedding`, `get_rope`.
- What calls it: `Qwen3Attention`.
- What it calls: PyTorch tensor ops, `lru_cache`.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Rotary embedding math, cached position tables, per-head position encoding.

### `nanovllm/layers/activation.py`

- Purpose: Implements the SwiGLU-style activation used in the MLP.
- Key classes/functions: `SiluAndMul`.
- What calls it: `Qwen3MLP`.
- What it calls: `torch.nn.functional.silu`.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Gated activations and compact compiled tensor helpers.

### `nanovllm/layers/sampler.py`

- Purpose: Samples token ids from logits with temperature scaling.
- Key classes/functions: `Sampler`.
- What calls it: `ModelRunner`.
- What it calls: PyTorch softmax and random tensor generation.
- Whether it is performance-critical: Yes.
- What concepts it teaches: Temperature scaling and Gumbel-max style sampling.

### `nanovllm/utils/context.py`

- Purpose: Stores per-step attention metadata for the active prefill or decode pass.
- Key classes/functions: `Context`, `get_context`, `set_context`, `reset_context`.
- What calls it: `ModelRunner`, `Attention`, `ParallelLMHead`.
- What it calls: Dataclass construction only.
- Whether it is performance-critical: Indirectly yes, because the attention path depends on it.
- What concepts it teaches: Shared execution context, prefill/decode metadata, simple runtime state passing.

### `nanovllm/utils/loader.py`

- Purpose: Loads weights from safetensor shards into the model.
- Key classes/functions: `default_weight_loader`, `load_model`.
- What calls it: `ModelRunner`.
- What it calls: `safe_open`, `model.get_parameter`, custom `weight_loader` hooks.
- Whether it is performance-critical: Not during token generation, but important during model startup.
- What concepts it teaches: Weight loading, packed parameter remapping, startup-time initialization.

### `bench.py`

- Purpose: Measures throughput under a synthetic multi-request load.
- Key classes/functions: `main`.
- What calls it: A user running the benchmark script directly.
- What it calls: `LLM`, `SamplingParams`, `LLM.generate`.
- Whether it is performance-critical: No, but it exercises performance-critical code.
- What concepts it teaches: Benchmark shape, warmup behavior, throughput measurement.

## Ambiguous or Easy-to-Misread Areas

- `LLM` is intentionally just an alias of `LLMEngine`; the public API surface is thinner than it first appears.
- `Scheduler.schedule()` switches between prefill and decode based on queue state, so understanding sequence state is necessary before reading tensor code.
- `ModelRunner.run()` both executes the model and performs sampling on rank 0, so compute and output selection live in the same layer.
- `Qwen3ForCausalLM.compute_logits()` can return `None` on non-zero ranks because logits are only gathered on rank 0.
