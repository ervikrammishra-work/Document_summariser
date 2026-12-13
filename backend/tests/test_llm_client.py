import httpx
from groq import AuthenticationError, APIConnectionError, RateLimitError
from types import SimpleNamespace
from backend.app.schemas.generation import StructuredRAGAnswer

from backend.app.services.generation.llm_client import GroqLLMClient, LLMConfigurationError, LLMError
from backend.app.services.generation.llm_client import ChatHistoryItem
from backend.app.services.generation.llm_client import _groq_strict_schema


def test_llm_requires_key_until_request(monkeypatch) -> None:
    from backend.app import config

    monkeypatch.setattr(config.settings, "groq_api_key", None)
    client = GroqLLMClient(api_key=None)
    try:
        client.generate("System", "Question")
    except LLMConfigurationError as exc:
        assert "GROQ_API_KEY" in str(exc)
    else:
        raise AssertionError("Missing API key was accepted.")


class FakeCompletions:
    def __init__(self, exc):
        self.exc = exc
    def create(self, **kwargs):
        raise self.exc


class FakeClient:
    def __init__(self, exc):
        self.chat = type("Chat", (), {"completions": FakeCompletions(exc)})()


def test_authentication_error_is_not_retried(monkeypatch) -> None:
    response = httpx.Response(401, request=httpx.Request("POST", "https://api.groq.com"))
    exc = AuthenticationError("bad key", response=response, body=None)
    client = GroqLLMClient(api_key="invalid", max_retries=2)
    client._client = FakeClient(exc)
    try:
        client.generate("system", "question")
    except LLMConfigurationError:
        pass
    else:
        raise AssertionError("Authentication failure was accepted.")


def test_timeout_is_transient_error(monkeypatch) -> None:
    exc = APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"), message="timeout")
    client = GroqLLMClient(api_key="test", max_retries=0)
    client._client = FakeClient(exc)
    try:
        client.generate("system", "question")
    except LLMError as exc:
        assert "network/API" in str(exc)
    else:
        raise AssertionError("Connection failure was accepted.")


def test_invalid_history_role_is_rejected() -> None:
    client = GroqLLMClient(api_key="test")
    try:
        client.generate("system", "question", [ChatHistoryItem(role="system", content="bad")])
    except LLMConfigurationError:
        pass
    else:
        raise AssertionError("Invalid history role was accepted.")


def test_rate_limit_error_is_reported_without_retry() -> None:
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    exc = RateLimitError("rate limited", response=response, body=None)
    client = GroqLLMClient(api_key="test", max_retries=0)
    client._client = FakeClient(exc)
    try:
        client.generate("system", "question")
    except LLMError as exc:
        assert "rate limit" in str(exc)
    else:
        raise AssertionError("Rate limit failure was accepted.")


def test_invalid_structured_response_is_rejected() -> None:
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{not-json"), finish_reason="stop")],
        model="openai/gpt-oss-20b",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
    )
    client = GroqLLMClient(api_key="test", max_retries=0)

    class Completions:
        def create(self, **kwargs):
            return response

    client._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    try:
        client.generate(
            "system",
            "question",
            structured_schema=StructuredRAGAnswer,
        )
    except LLMError as exc:
        assert "structured-output" in str(exc)
    else:
        raise AssertionError("Malformed structured response was accepted.")
