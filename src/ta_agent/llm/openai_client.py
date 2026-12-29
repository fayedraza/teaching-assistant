"""OpenAI adapter: Chat Completions with strict JSON-schema structured output."""

from __future__ import annotations

import json
from typing import Any, Optional

from ta_agent.grader import LLMOutputError
from ta_agent.llm import LLMConfigError

# Keywords some strict structured-output modes reject. Dropping them is safe:
# the grader re-validates every value (ranges, steps, counts) itself.
_UNSUPPORTED_KEYWORDS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "pattern",
        "format",
    }
)


def strict_schema(node: Any) -> Any:
    """Copy of a JSON schema without unsupported keywords (property names are kept)."""
    if isinstance(node, list):
        return [strict_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED_KEYWORDS:
            continue
        if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            out[key] = {name: strict_schema(sub) for name, sub in value.items()}
        else:
            out[key] = strict_schema(value)
    return out


class OpenAIClient:
    """`LLMClient` for the OpenAI Chat Completions API."""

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
                import openai
            except ImportError as exc:
                raise LLMConfigError(
                    "the openai SDK is not installed; run: pip install 'ta-agent[openai]'"
                ) from exc
            client = openai.OpenAI(api_key=api_key)
        # The key lives only inside the SDK client; it is not kept on this object.
        self._client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def __repr__(self) -> str:
        return f"OpenAIClient(model={self.model!r})"

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "grade_submission",
                    "schema": strict_schema(schema),
                    "strict": True,
                },
            },
            "max_completion_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        # Transport/auth/rate-limit errors (openai.APIError) propagate on purpose.
        response = self._client.chat.completions.create(**kwargs)

        if not response.choices:
            raise LLMOutputError("the model returned no choices")
        choice = response.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise LLMOutputError(
                f"reply was cut off at max_tokens={self.max_tokens}; raise llm.max_tokens"
            )
        message = choice.message
        refusal = getattr(message, "refusal", None)
        if refusal:
            raise LLMOutputError(f"the model refused: {refusal}")
        content = getattr(message, "content", None)
        if not content:
            raise LLMOutputError("the model returned an empty reply")
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMOutputError(f"reply is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise LLMOutputError(f"reply must be a JSON object, got {type(data).__name__}")
        return data
