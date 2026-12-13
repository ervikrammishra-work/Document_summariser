import json
import time
from dataclasses import dataclass
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from backend.app.config import settings
from backend.app.schemas.generation import GenerationResult


class LLMError(RuntimeError):
    pass


class LLMConfigurationError(LLMError):
    pass


@dataclass(frozen=True)
class ChatHistoryItem:
    role: str
    content: str


def _groq_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Add strict JSON-object constraints required by Groq structured outputs."""
    result = json.loads(json.dumps(schema))

    def transform(node: dict[str, Any]) -> None:
        if node.get("type") == "object":
            node["additionalProperties"] = False
            properties = node.get("properties")
            if isinstance(properties, dict):
                node["required"] = list(properties)
                for value in properties.values():
                    if isinstance(value, dict):
                        transform(value)
        if isinstance(node.get("$defs"), dict):
            for definition in node["$defs"].values():
                if isinstance(definition, dict):
                    transform(definition)
        for key in ("items", "prefixItems", "contains"):
            value = node.get(key)
            if isinstance(value, dict):
                transform(value)
        for key in ("anyOf", "oneOf", "allOf"):
            value = node.get(key)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        transform(item)

    transform(result)
    return result


class GroqLLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.groq_api_key
        self.model = model or settings.groq_model
        self.timeout = timeout if timeout is not None else settings.llm_timeout_seconds
        self.max_retries = max_retries if max_retries is not None else settings.llm_max_retries
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else settings.llm_max_output_tokens
        )
        self._client: Groq | None = None

    def _get_client(self) -> Groq:
        if not self.api_key:
            raise LLMConfigurationError(
                "GROQ_API_KEY is not configured. Set it in the local .env file."
            )
        if self._client is None:
            # SDK retries are disabled here; this wrapper owns the bounded retry policy.
            self._client = Groq(
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=0,
            )
        return self._client

    def generate(
        self,
        system_instructions: str,
        user_message: str,
        history: list[ChatHistoryItem] | None = None,
        structured_schema: type[BaseModel] | None = None,
        schema_name: str = "structured_answer",
    ) -> GenerationResult:
        if not system_instructions.strip():
            raise LLMConfigurationError("System instructions cannot be empty.")
        if not user_message.strip():
            raise LLMConfigurationError("User message cannot be empty.")

        messages: list[dict[str, str]] = [{"role": "system", "content": system_instructions}]
        for item in history or []:
            if item.role not in {"user", "assistant"}:
                raise LLMConfigurationError("Conversation history role must be user or assistant.")
            messages.append({"role": item.role, "content": item.content})
        messages.append({"role": "user", "content": user_message})

        kwargs: dict[str, Any] = {
            "messages": messages,
            "model": self.model,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_output_tokens,
        }
        if structured_schema is not None:
            schema = _groq_strict_schema(structured_schema.model_json_schema())
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            }

        client = self._get_client()
        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.chat.completions.create(**kwargs)
                break
            except (AuthenticationError,) as exc:
                raise LLMConfigurationError("Groq authentication failed. Check GROQ_API_KEY.") from exc
            except RateLimitError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise LLMError("Groq rate limit reached. Retry later.") from exc
                time.sleep(2 ** attempt)
            except (APIConnectionError, APIStatusError) as exc:
                last_error = exc
                if isinstance(exc, APIStatusError) and getattr(exc, "status_code", 0) in {400, 404, 422}:
                    raise LLMError(f"Groq request/model configuration failed: {exc}") from exc
                if attempt >= self.max_retries:
                    raise LLMError("Groq network/API request failed.") from exc
                time.sleep(2 ** attempt)
        else:
            raise LLMError("Groq request failed.") from last_error

        latency = time.perf_counter() - started
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise LLMError("Groq returned no choices.")
        content = getattr(choices[0].message, "content", None)
        if not content or not content.strip():
            raise LLMError("Groq returned an empty response.")
        usage = getattr(response, "usage", None)

        result = GenerationResult(
            content=content,
            model=getattr(response, "model", None) or self.model,
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            generation_latency=latency,
            finish_reason=getattr(choices[0], "finish_reason", None),
        )

        if structured_schema is not None:
            try:
                parsed = json.loads(content)
                structured_schema.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise LLMError("Groq returned content that failed structured-output validation.") from exc
        return result
