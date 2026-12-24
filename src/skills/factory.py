# Skill LLM factory — standalone function for creating LLM instances from config.
#
# Previously skills had to do: BaseAgent(config)._make_llm(temperature=0.3)
# which instantiates a BaseAgent just to call a protected method.
# This factory provides a clean, public API for any module that needs an LLM.

from __future__ import annotations

from langchain_openai import ChatOpenAI

from ..config import Configuration


def create_llm(
    config: Configuration,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: int | None = None,
    max_retries: int = 1,
) -> ChatOpenAI:
    """Create a ChatOpenAI instance from config with optional overrides.

    Provides the same functionality as BaseAgent._make_llm() but as a
    standalone function — no BaseAgent instantiation needed.
    """
    return ChatOpenAI(
        model=model or config.llm_model_id,
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        temperature=temperature if temperature is not None else config.llm_temperature,
        max_tokens=max_tokens or config.llm_max_tokens,
        timeout=timeout,
        max_retries=max_retries,
    )
