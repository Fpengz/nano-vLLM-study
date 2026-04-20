"""High-level language model entrypoint."""

from nanovllm.engine.llm_engine import LLMEngine


class LLM(LLMEngine):
    """Convenience alias for the main engine class."""
