"""LLM clients implementing `LLMClient` from interfaces.py.

API keys are read from the environment variable named in the config
(`llm.api_key_env`) and passed straight to the provider SDK. They are never
stored on our objects, logged, printed, or included in error messages.

Adapters raise `ta_agent.grader.LLMOutputError` when the reply cannot be used
as JSON (the grader retries those) and let SDK transport errors propagate.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from ta_agent.interfaces import LLMClient

if TYPE_CHECKING:
    from ta_agent.config import LLMConfig

__all__ = ["LLMConfigError", "build_llm_client", "read_api_key"]


class LLMConfigError(RuntimeError):
    """The LLM client cannot be built (missing key or SDK). Safe to show to the user."""


def read_api_key(env_name: str) -> str:
    value = os.environ.get(env_name, "").strip()
    if not value:
        raise LLMConfigError(
            f"environment variable {env_name} is not set; export your API key there "
            "(it is named by llm.api_key_env in the config)"
        )
    return value


def build_llm_client(cfg: "LLMConfig") -> LLMClient:
    api_key = read_api_key(cfg.resolved_api_key_env)
    if cfg.provider == "anthropic":
        from ta_agent.llm.anthropic_client import AnthropicClient

        return AnthropicClient(
            cfg.model, api_key, temperature=cfg.temperature, max_tokens=cfg.max_tokens
        )
    if cfg.provider == "openai":
        from ta_agent.llm.openai_client import OpenAIClient

        return OpenAIClient(
            cfg.model, api_key, temperature=cfg.temperature, max_tokens=cfg.max_tokens
        )
    raise LLMConfigError(f"unknown llm.provider {cfg.provider!r}; expected anthropic or openai")
