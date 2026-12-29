"""Anthropic adapter: structured output via a forced tool call.

The grader's JSON schema is used as the tool's input_schema and the tool is
forced with tool_choice, so the reply arrives as an already-parsed object.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ta_agent.grader import LLMOutputError
from ta_agent.llm import LLMConfigError

_TOOL_NAME = "submit_grade"


class AnthropicClient:
    """`LLMClient` for the Anthropic Messages API."""

    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        temperature: Optional[float] = 0.0,
        max_tokens: int = 4096,
        client: Any = None,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise LLMConfigError(
                    "the anthropic SDK is not installed; run: pip install 'ta-agent[anthropic]'"
                ) from exc
            client = anthropic.Anthropic(api_key=api_key)
        # The key lives only inside the SDK client; it is not kept on this object.
        self._client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def __repr__(self) -> str:
        return f"AnthropicClient(model={self.model!r})"

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "tools": [
                {
                    "name": _TOOL_NAME,
                    "description": "Submit the rubric grade for the submission.",
                    "input_schema": schema,
                }
            ],
            "tool_choice": {"type": "tool", "name": _TOOL_NAME},
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        # Transport/auth/rate-limit errors (anthropic.APIError) propagate on purpose.
        response = self._client.messages.create(**kwargs)

        if getattr(response, "stop_reason", None) == "max_tokens":
            raise LLMOutputError(
                f"reply was cut off at max_tokens={self.max_tokens}; raise llm.max_tokens"
            )
        for block in getattr(response, "content", []) or []:
            if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == _TOOL_NAME:
                data = block.input
                if isinstance(data, str):
                    try:
                        data = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise LLMOutputError(f"tool input is not valid JSON: {exc}") from exc
                if not isinstance(data, dict):
                    raise LLMOutputError(
                        f"tool input must be a JSON object, got {type(data).__name__}"
                    )
                return data
        raise LLMOutputError("the model did not return the structured grade")
